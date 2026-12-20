"""Train one registered four-channel segmentation model.

Examples:
    python train_multilabel.py --config experiments/configs/M01_unetpp_resnet34.yaml
    python train_multilabel.py --config experiments/configs/M02_unet_efficientnet_b0.yaml
"""

from __future__ import annotations

import argparse
import csv
import copy
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.experiment_console.config import config_yaml
from src.experiment_console.selection import (
    save_selection_manifest,
    select_split,
    tile_rows_for_selection,
)
from src.experiment_console.empty_tiles import (
    EmptyTileEpochSampler,
    inspect_training_tiles,
    load_hard_negative_weights,
    select_training_validation_rows,
)
from src.experiment_console.tile_cache import current_cache_path
from src.experiment_console.telemetry import HardwareTelemetry
from src.models import MODEL_REGISTRY, build_multilabel_model
from src.multilabel_dataset import MultiLabelSteelTileDataset
from src.multilabel_loss import build_multilabel_loss
from src.multilabel_metrics import MultiLabelMetricsAccumulator
from src.utils import get_device, load_checkpoint, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              accumulation_steps: int = 1, amp: bool = True,
              channels_last: bool = False, grad_clip: float = 1.0,
              progress_callback=None, phase: str = "training",
              monitor_interval: int = 100, freeze_encoder: bool = False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_encoder:
        encoder = _model_encoder(model)
        if encoder is not None:
            encoder.eval()
    metrics = MultiLabelMetricsAccumulator(device=device)
    total_loss = torch.zeros((), device=device)
    seen = 0
    num_batches = len(loader)
    accumulation_steps = max(1, int(accumulation_steps))
    if training:
        optimizer.zero_grad(set_to_none=True)

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch_idx, (images, targets) in enumerate(
                tqdm(loader, leave=False, disable=not training)):
            if channels_last:
                images = images.to(device, non_blocking=True,
                                   memory_format=torch.channels_last)
            else:
                images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", enabled=amp and device == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite {'training' if training else 'validation'} loss "
                    f"at batch {batch_idx}")

            if training:
                group_start = (batch_idx // accumulation_steps) * accumulation_steps
                group_size = min(accumulation_steps, num_batches - group_start)
                scaled_loss = loss / group_size
                if scaler is None:
                    scaled_loss.backward()
                else:
                    scaler.scale(scaled_loss).backward()

                should_step = ((batch_idx + 1) % accumulation_steps == 0
                               or batch_idx + 1 == num_batches)
                if should_step:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if scaler is None:
                        optimizer.step()
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            metrics.update(logits.detach(), targets)
            total_loss += loss.detach() * len(images)
            seen += len(images)
            if (progress_callback is not None
                    and ((batch_idx + 1) % max(1, monitor_interval) == 0
                         or batch_idx + 1 == num_batches)):
                progress_callback(
                    phase=phase, batch=batch_idx + 1, batches=num_batches,
                    loss=float(loss.detach().item()), elapsed=time.time(),
                )

    return float((total_loss / max(seen, 1)).item()), metrics.compute()


def _save_checkpoint(path, *, model, optimizer, scheduler, scaler, epoch,
                     best_metric, epochs_without_improvement, history, config,
                     sampler_generator, loader_generator, metadata=None):
    payload = {
        "model_id": config["model"]["id"],
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "config": config,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "sampler_generator_state": sampler_generator.get_state(),
        "loader_generator_state": loader_generator.get_state(),
        "metadata": metadata or {},
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def _write_json_atomic(path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def _model_encoder(model):
    base = model
    while hasattr(base, "model") and not hasattr(base, "encoder"):
        base = base.model
    return getattr(base, "encoder", None)


def _set_encoder_trainable(model, trainable: bool) -> None:
    encoder = _model_encoder(model)
    if encoder is not None:
        for parameter in encoder.parameters():
            parameter.requires_grad_(trainable)


def _write_history_csv(path: Path, history: list[dict]) -> None:
    flattened = []
    for row in history:
        record = {key: value for key, value in row.items() if key != "val_per_class"}
        for class_name, metrics in row.get("val_per_class", {}).items():
            record[f"{class_name}_dice"] = metrics.get("pooled_dice")
            record[f"{class_name}_iou"] = metrics.get("iou")
        flattened.append(record)
    if not flattened:
        return
    fields = list(dict.fromkeys(key for row in flattened for key in row))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flattened)
    os.replace(temporary, path)


def _control_action(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "run"
    state = json.loads(path.read_text(encoding="utf-8"))
    action = str(state.get("action", "run")).lower()
    if action not in {"run", "pause", "cancel"}:
        raise ValueError(f"Invalid training control action {action!r} in {path}")
    return action


def _wait_for_control(path: Path | None, status_path: Path,
                      status: dict) -> bool:
    while True:
        action = _control_action(path)
        if action == "cancel":
            status["state"] = "CANCELLED"
            _write_json_atomic(status_path, status)
            return False
        if action == "run":
            return True
        status["state"] = "PAUSED"
        _write_json_atomic(status_path, status)
        time.sleep(1)


def _atomic_json(path: Path, value: dict) -> None:
    _write_json_atomic(path, value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-id", choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--resume")
    parser.add_argument("--resume-mode", choices=("resume", "extend", "finetune"),
                        default="resume")
    parser.add_argument("--additional-epochs", type=int)
    parser.add_argument("--scheduler-policy", choices=("restart", "continue"),
                        default="restart")
    parser.add_argument("--experiment-name")
    parser.add_argument("--experiment-id")
    parser.add_argument("--parent-experiment")
    parser.add_argument("--output-dir")
    parser.add_argument("--selection-manifest")
    parser.add_argument("--control-file")
    parser.add_argument("--queue-position", type=int, default=1)
    parser.add_argument("--queue-total", type=int, default=1)
    parser.add_argument("--monitor-interval", type=int, default=100)
    parser.add_argument("--empty-fraction", type=float)
    parser.add_argument("--val-every", type=int)
    parser.add_argument("--train-val-percent", type=float)
    parser.add_argument("--hard-negative-weights")
    args = parser.parse_args()

    config = load_config(args.config)
    model_cfg = config.setdefault("model", {})
    data_cfg = config.setdefault("data", {})
    train_cfg = config.setdefault("training", {})
    if args.model_id:
        model_cfg["id"] = args.model_id
    for argument, config_key in (
            (args.empty_fraction, "empty_fraction"),
            (args.val_every, "val_every"),
            (args.train_val_percent, "validation_subset_percent"),
            (args.hard_negative_weights, "hard_negative_weights")):
        if argument is not None:
            train_cfg[config_key] = argument
    model_id = model_cfg.get("id")
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown or missing model.id: {model_id!r}")
    from src.experiment_console.config import validate_experiment_config
    config = validate_experiment_config(config)
    model_cfg, data_cfg, train_cfg = (
        config["model"], config["data"], config["training"])
    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    accumulation = int(train_cfg["gradient_accumulation_steps"])
    workers = int(data_cfg["num_workers"])
    seed = int(train_cfg["seed"])

    experiment_name = args.experiment_name or config.get("experiment", {}).get("name")
    experiment_name = experiment_name or model_id.lower()
    output_dir = (resolve_path(args.output_dir) if args.output_dir else
                  PROJECT_ROOT / "outputs" / "multilabel" / experiment_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "training_status.json"
    experiment_path = output_dir / "experiment.json"
    control_path = Path(args.control_file) if args.control_file else None
    if control_path is not None and not control_path.is_absolute():
        control_path = resolve_path(control_path)

    resume_checkpoint = load_checkpoint(args.resume) if args.resume else None
    if args.resume_mode != "resume" and resume_checkpoint is None:
        raise ValueError(f"--resume is required for resume-mode={args.resume_mode}")
    if args.resume_mode == "extend":
        if args.additional_epochs is None or args.additional_epochs < 1:
            raise ValueError("extend mode requires --additional-epochs greater than zero")
        epochs = int(resume_checkpoint["epoch"]) + args.additional_epochs
        train_cfg["epochs"] = epochs
    elif args.additional_epochs is not None:
        raise ValueError("--additional-epochs is valid only with --resume-mode extend")
    if resume_checkpoint is not None:
        if resume_checkpoint.get("model_id") != model_id:
            raise ValueError(
                f"Checkpoint is for {resume_checkpoint.get('model_id')}, not {model_id}")
        if args.resume_mode == "resume":
            saved_config = resume_checkpoint.get("config")
            if saved_config is not None and saved_config != config:
                raise ValueError(
                    "Resume config differs from the checkpoint. Resume requires the "
                    "same model, data manifest, optimizer, and training settings.")
        elif args.resume_mode == "extend":
            saved_config = copy.deepcopy(resume_checkpoint.get("config") or {})
            current_config = copy.deepcopy(config)
            saved_config.get("training", {}).pop("epochs", None)
            current_config.get("training", {}).pop("epochs", None)
            saved_config.pop("experiment", None)
            current_config.pop("experiment", None)
            saved_config.get("data", {}).pop("selection_manifest", None)
            current_config.get("data", {}).pop("selection_manifest", None)
            if saved_config and saved_config != current_config:
                raise ValueError(
                    "Extend may change only the epoch budget; use finetune for "
                    "different data or hyperparameters.")

    set_seed(seed)
    sampler_generator = torch.Generator().manual_seed(seed)
    loader_generator = torch.Generator().manual_seed(seed + 1)
    device = get_device()
    if device != "cuda":
        raise RuntimeError(
            "CUDA is required by this RTX 3050 profile. Install a CUDA-enabled "
            "PyTorch build or use the legacy CPU-capable trainer.")
    properties = torch.cuda.get_device_properties(0)
    print(f"GPU: {properties.name} ({properties.total_memory / 1024 ** 3:.1f} GiB)")
    torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", False))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    channels_last = bool(train_cfg.get("channels_last", True))
    amp_enabled = bool(train_cfg.get("amp", True))
    print(f"Experiment {args.experiment_id or experiment_name} | "
          f"queue={args.queue_position}/{args.queue_total} | "
          f"model={model_id} | batch={batch_size} x {accumulation} | "
          f"epochs={epochs}")

    tiles_csv = resolve_path(data_cfg.get("tiles_csv", "data/processed/tiles.csv"))
    splits_csv = resolve_path(data_cfg.get("splits_csv", "data/processed/splits.csv"))
    image_dir = resolve_path(data_cfg.get("img_dir", "data/raw/images"))
    mask_dir = resolve_path(data_cfg.get(
        "multilabel_mask_dir", "data/processed/multilabel_masks"))
    tile_shape = tuple(int(value) for value in data_cfg["tile_shape"])
    image_shape = tuple(int(value) for value in data_cfg["image_shape"])
    selection_path = (Path(args.selection_manifest) if args.selection_manifest else
                      Path(data_cfg.get("selection_manifest", "")))
    if selection_path and not selection_path.is_absolute():
        selection_path = resolve_path(selection_path)
    if selection_path and selection_path.is_file():
        selection_data = json.loads(selection_path.read_text(encoding="utf-8"))
        train_selection = selection_data["train"]
        val_selection = selection_data["validation"]
    else:
        selection_path = output_dir / "dataset_selection.json"
        train_selection = select_split(
            splits_csv, "train", float(data_cfg["train_percent"]), seed,
            tile_shape, image_shape)
        val_selection = select_split(
            splits_csv, "val", float(data_cfg["val_percent"]), seed,
            tile_shape, image_shape)
        save_selection_manifest(selection_path, train_selection, val_selection)
    train_rows = tile_rows_for_selection(tiles_csv, train_selection, "train")
    val_rows = tile_rows_for_selection(tiles_csv, val_selection, "val")
    cache_dir = current_cache_path(config)
    if cache_dir is not None:
        print(f"Using precomputed uint8 train/validation tile cache: {cache_dir}")
    else:
        print("No matching offline tile cache; using the original image/mask loader.")
    tile_stats = inspect_training_tiles(
        train_rows, mask_dir, tile_shape, cache_dir=cache_dir)
    if not tile_stats["pixel_conservation_passed"]:
        raise RuntimeError("Training tile ground-truth conservation preflight failed")
    empty_fraction = float(train_cfg.get("empty_fraction", 0.15))
    hard_negative_weights = load_hard_negative_weights(
        train_cfg.get("hard_negative_weights"), train_rows)
    sampler = EmptyTileEpochSampler(
        tile_stats["empty_flags"], empty_fraction, seed,
        hard_negative_weights=hard_negative_weights)
    print(
        "Training mask preflight passed: "
        f"{tile_stats['defect_tile_count']} defect tiles, "
        f"{tile_stats['empty_available']} empty tiles available; "
        f"{tile_stats['full_mask_defect_pixels']} ground-truth defect pixels "
        "conserved across the selected train images.")
    train_ds = MultiLabelSteelTileDataset(
        tiles_csv, image_dir, mask_dir, split="train", tile_size=tile_shape,
        use_clahe=bool(data_cfg["use_clahe"]),
        augment=train_cfg["augmentation"] != "none",
        aug_strength=(train_cfg["augmentation"] if train_cfg["augmentation"] != "none"
                      else "weak"),
        normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
        image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
        image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)),
        rows=pd.DataFrame(train_rows), cache_dir=cache_dir)
    val_ds = MultiLabelSteelTileDataset(
        tiles_csv, image_dir, mask_dir, split="val", tile_size=tile_shape,
        use_clahe=bool(data_cfg["use_clahe"]), augment=False,
        normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
        image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
        image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)),
        rows=pd.DataFrame(val_rows), cache_dir=cache_dir)
    training_val_percent = float(
        train_cfg.get("validation_subset_percent", 100.0))
    train_val_rows = select_training_validation_rows(
        val_rows, val_selection, training_val_percent)
    if len(train_val_rows) == len(val_rows):
        train_val_ds = val_ds
    else:
        train_val_ds = MultiLabelSteelTileDataset(
            tiles_csv, image_dir, mask_dir, split="val", tile_size=tile_shape,
            use_clahe=bool(data_cfg["use_clahe"]), augment=False,
            normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
            image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)),
            rows=pd.DataFrame(train_val_rows), cache_dir=cache_dir)
    selection_copy = output_dir / "dataset_selection.json"
    if selection_path.resolve() != selection_copy.resolve():
        save_selection_manifest(selection_copy, train_selection, val_selection)
    data_cfg["selection_manifest"] = str(selection_copy)

    pin_memory = bool(train_cfg.get("pin_memory", True))
    persistent_workers = bool(
        train_cfg.get("persistent_workers", workers > 0)) and workers > 0
    loader_options = {
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
        "generator": loader_generator,
    }
    if workers:
        loader_options["prefetch_factor"] = int(train_cfg.get("prefetch_factor", 2))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler, shuffle=False,
        drop_last=False, **loader_options)
    full_val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False,
        **loader_options)
    train_val_loader = (
        full_val_loader if train_val_ds is val_ds else
        DataLoader(train_val_ds, batch_size=batch_size, shuffle=False,
                   drop_last=False, **loader_options))

    encoder_weights = (None if resume_checkpoint is not None else
                       model_cfg.get("encoder_weights", "imagenet"))
    model = build_multilabel_model(
        model_id, encoder_weights=encoder_weights,
        gradient_checkpointing=bool(model_cfg["gradient_checkpointing"])).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = build_multilabel_loss(
        train_cfg["loss"],
        bce_weight=float(train_cfg.get("bce_weight", 1.0)),
        dice_weight=float(train_cfg.get("dice_weight", 1.0)),
    ).to(device)
    optimizer_name = train_cfg["optimizer"]
    optimizer_options = {"lr": float(train_cfg["lr"]),
                         "weight_decay": float(train_cfg.get("weight_decay", 1e-4))}
    if optimizer_name == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False, **optimizer_options)
    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), **optimizer_options)
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), momentum=float(train_cfg.get("momentum", 0.9)),
            **optimizer_options)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    start_epoch = 0
    best_metric = -float("inf")
    epochs_without_improvement = 0
    history = []
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state"])
        start_epoch = int(resume_checkpoint["epoch"]) if args.resume_mode != "finetune" else 0
        if args.resume_mode in {"resume", "extend"}:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
            if args.resume_mode == "resume":
                scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
            elif args.scheduler_policy == "continue":
                scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
            else:
                for group in optimizer.param_groups:
                    group["lr"] = float(train_cfg["lr"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(epochs - start_epoch, 1))
            if scaler is not None and resume_checkpoint.get("scaler_state"):
                scaler.load_state_dict(resume_checkpoint["scaler_state"])
            best_metric = float(resume_checkpoint["best_metric"])
            epochs_without_improvement = int(
                resume_checkpoint["epochs_without_improvement"])
            history = list(resume_checkpoint.get("history", []))
            for key, setter in (
                ("python_rng_state", random.setstate),
                ("numpy_rng_state", np.random.set_state),
                ("torch_rng_state", torch.set_rng_state),
                ("sampler_generator_state", sampler_generator.set_state),
                ("loader_generator_state", loader_generator.set_state),
            ):
                if key in resume_checkpoint:
                    setter(resume_checkpoint[key])
            if torch.cuda.is_available() and "cuda_rng_state_all" in resume_checkpoint:
                torch.cuda.set_rng_state_all(resume_checkpoint["cuda_rng_state_all"])
        else:
            history = []
            if args.parent_experiment is None:
                args.parent_experiment = resume_checkpoint.get("metadata", {}).get(
                    "experiment_id")
        print(f"Checkpoint loaded for {args.resume_mode} from epoch "
              f"{resume_checkpoint['epoch']}")

    config["experiment"] = config.get("experiment", {})
    config["experiment"].update({
        "experiment_id": args.experiment_id or experiment_name,
        "parent_experiment": args.parent_experiment,
        "continuation_mode": args.resume_mode if resume_checkpoint else "new",
        "scheduler_policy": args.scheduler_policy if args.resume_mode == "extend" else None,
    })
    (output_dir / "resolved_config.yaml").write_text(
        config_yaml(config), encoding="utf-8")
    patience = (int(train_cfg.get("early_stopping_patience", 8))
                if train_cfg.get("early_stopping", True) else 0)
    min_delta = float(train_cfg.get("early_stopping_min_delta", 0.001))
    experiment_record = {
        "experiment_id": args.experiment_id or experiment_name,
        "parent_experiment": args.parent_experiment,
        "model_id": model_id,
        "architecture": MODEL_REGISTRY[model_id]["name"],
        "parameters": parameter_count,
        "gpu_name": properties.name,
        "total_vram_gib": properties.total_memory / (1024 ** 3),
        "hardware_stats_file": str(output_dir / "hardware_stats.json"),
        "status": "RUNNING",
        "config": config,
        "selection_manifest": str(selection_copy),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "queue_position": args.queue_position,
        "queue_total": args.queue_total,
        "gpu_name": properties.name,
        "total_vram_gib": properties.total_memory / (1024 ** 3),
    }
    _atomic_json(experiment_path, experiment_record)
    hardware_telemetry = HardwareTelemetry(
        output_dir / "hardware_stats.json", interval_seconds=5.0)
    hardware_telemetry.start()
    if args.resume_mode == "extend" and args.resume:
        previous_best = Path(args.resume).with_name("best.pth")
        if previous_best.is_file() and not (output_dir / "best.pth").exists():
            shutil.copy2(previous_best, output_dir / "best.pth")

    status = {
        "experiment_id": args.experiment_id or experiment_name,
        "model_id": model_id,
        "state": "RUNNING",
        "epoch": start_epoch,
        "epochs": epochs,
        "queue_position": args.queue_position,
        "queue_total": args.queue_total,
        "train_tiles": len(train_ds),
        "validation_tiles": len(val_ds),
        "training_validation_tiles": len(train_val_ds),
        "validation_every": int(train_cfg.get("val_every", 1)),
        "training_validation_percent": training_val_percent,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    _atomic_json(status_path, status)
    total_start = time.time()
    completed = False
    for epoch_index in range(start_epoch, epochs):
        if not _wait_for_control(control_path, status_path, status):
            break
        free_gib = shutil.disk_usage(output_dir).free / (1024 ** 3)
        minimum_free = float(train_cfg.get("minimum_free_gib", 1.0))
        if free_gib < minimum_free:
            raise OSError(
                f"Free disk space fell below {minimum_free:.1f} GiB "
                f"({free_gib:.2f} GiB remains)")
        epoch_start = time.time()
        sampler.set_epoch(epoch_index)
        epoch_sampling = sampler.selection
        validate_this_epoch = (
            (epoch_index + 1) % int(train_cfg.get("val_every", 1)) == 0
            or epoch_index + 1 == epochs
        )
        encoder_trainable = epoch_index >= int(train_cfg.get("freeze_encoder_epochs", 0))
        _set_encoder_trainable(model, encoder_trainable)
        status.update({
            "state": "RUNNING",
            "epoch": epoch_index + 1,
            "phase": "training",
            "batch": 0,
            "batches": len(train_loader),
            "defect_tiles": epoch_sampling["defect_tile_count"],
            "empty_sampled": epoch_sampling["empty_sampled"],
            "empty_available": epoch_sampling["empty_available"],
            "validation_scheduled": validate_this_epoch,
        })
        last_progress_time = time.time()
        last_progress_batch = 0
        last_progress_samples = 0
        last_progress_phase = "training"

        def progress_callback(**progress):
            nonlocal last_progress_time, last_progress_batch
            nonlocal last_progress_samples, last_progress_phase
            now = time.time()
            if progress["phase"] != last_progress_phase:
                last_progress_time = now
                last_progress_batch = 0
                last_progress_samples = 0
                last_progress_phase = progress["phase"]
            current_samples = int(progress["batch"]) * batch_size
            interval = max(now - last_progress_time, 1e-6)
            batch_delta = max(int(progress["batch"]) - last_progress_batch, 1)
            status.update(progress)
            status["elapsed_seconds"] = now - total_start
            status["lr"] = float(optimizer.param_groups[0]["lr"])
            status["samples_per_second"] = (
                max(current_samples - last_progress_samples, 0) / interval)
            status["peak_allocated_gib"] = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch.cuda.is_available() else None)
            status["peak_reserved_gib"] = (
                torch.cuda.max_memory_reserved() / (1024 ** 3)
                if torch.cuda.is_available() else None)
            from src.experiment_console.benchmark import _gpu_utilization
            status["gpu_utilization_percent"] = _gpu_utilization()
            step_seconds = interval / batch_delta
            remaining_current = (
                int(progress["batches"]) - int(progress["batch"])) * step_seconds
            if progress["phase"] == "training":
                if validate_this_epoch:
                    remaining_current += len(train_val_loader) * step_seconds
            prior_epoch_times = [item["epoch_seconds"] for item in history
                                 if item.get("epoch_seconds")]
            epoch_seconds_estimate = (
                sum(prior_epoch_times) / len(prior_epoch_times)
                if prior_epoch_times else
                (len(train_loader)
                 + (len(train_val_loader) if validate_this_epoch else 0))
                * step_seconds)
            remaining_epochs = max(epochs - epoch_index - 1, 0)
            remaining = remaining_current + remaining_epochs * epoch_seconds_estimate
            status["estimated_remaining_seconds"] = remaining
            status["expected_completion"] = datetime.fromtimestamp(
                datetime.now().astimezone().timestamp() + remaining
            ).astimezone().isoformat(timespec="minutes")
            _atomic_json(status_path, status)
            last_progress_time = now
            last_progress_batch = int(progress["batch"])
            last_progress_samples = current_samples

        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler,
            accumulation_steps=accumulation, amp=amp_enabled,
            channels_last=channels_last,
            grad_clip=float(train_cfg.get("grad_clip", 1.0)),
            progress_callback=progress_callback,
            monitor_interval=args.monitor_interval,
            freeze_encoder=not encoder_trainable)
        val_loss = None
        val_metrics = None
        if validate_this_epoch:
            val_loss, val_metrics = run_epoch(
                model, train_val_loader, criterion, device, amp=amp_enabled,
                channels_last=channels_last, progress_callback=progress_callback,
                phase="tile_validation", monitor_interval=args.monitor_interval)
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step()
        score = (float(val_metrics["mean_defect_dice"])
                 if val_metrics is not None else None)
        improved = False
        if score is not None:
            improved = score > best_metric + min_delta
            if improved:
                best_metric = score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        epoch_seconds = time.time() - epoch_start
        record = {
            "epoch": epoch_index + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_mean_defect_dice": train_metrics["mean_defect_dice"],
            "val_mean_defect_dice": score,
            "val_per_class": val_metrics["per_class"] if val_metrics else None,
            "lr": lr_used,
            "epoch_seconds": epoch_seconds,
            "validation_kind": (
                "tile-level-training-subset"
                if training_val_percent < 100 else "tile-level")
                if validate_this_epoch else "skipped-by-val-every",
            "defect_tiles": epoch_sampling["defect_tile_count"],
            "empty_sampled": epoch_sampling["empty_sampled"],
            "empty_available": epoch_sampling["empty_available"],
            "effective_batch_size": batch_size * accumulation,
            "validation_subset_percent": training_val_percent,
        }
        history.append(record)
        val_result = (
            f"val_loss={val_loss:.4f} tile_val_mean_defect_dice={score:.4f}"
            if val_loss is not None and score is not None
            else "validation=skipped")
        print(
            f"Epoch {epoch_index + 1}/{epochs}: train_loss={train_loss:.4f} "
            f"{val_result} defect_tiles={epoch_sampling['defect_tile_count']} "
            f"empty_sampled={epoch_sampling['empty_sampled']}/"
            f"{epoch_sampling['empty_available']} "
            f"lr={lr_used:.2e} time={epoch_seconds:.1f}s")
        _save_checkpoint(
            output_dir / "last.pth", model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, epoch=epoch_index + 1,
            best_metric=best_metric,
            epochs_without_improvement=epochs_without_improvement,
            history=history, config=config, sampler_generator=sampler_generator,
            loader_generator=loader_generator,
            metadata={"experiment_id": args.experiment_id or experiment_name,
                      "parent_experiment": args.parent_experiment})
        _write_json_atomic(output_dir / "history.json", history)
        _write_history_csv(output_dir / "history.csv", history)
        if improved:
            _save_checkpoint(
                output_dir / "best.pth", model=model, optimizer=optimizer,
                scheduler=scheduler, scaler=scaler, epoch=epoch_index + 1,
                best_metric=best_metric,
                epochs_without_improvement=epochs_without_improvement,
                history=history, config=config, sampler_generator=sampler_generator,
                loader_generator=loader_generator,
                metadata={"experiment_id": args.experiment_id or experiment_name,
                          "parent_experiment": args.parent_experiment})
        status.update({
            "state": "RUNNING",
            "epoch": epoch_index + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "tile_validation_mean_defect_dice": score,
            "validation_per_class": val_metrics["per_class"] if val_metrics else None,
            "learning_rate": lr_used,
            "elapsed_seconds": time.time() - total_start,
            "best_checkpoint": str(output_dir / "best.pth")
            if (output_dir / "best.pth").exists() else None,
        })
        _atomic_json(status_path, status)
        experiment_record["last_epoch"] = epoch_index + 1
        experiment_record["best_tile_validation_mean_defect_dice"] = best_metric
        experiment_record["history_file"] = str(output_dir / "history.json")
        _atomic_json(experiment_path, experiment_record)
        if (validate_this_epoch and patience > 0
                and epochs_without_improvement >= patience):
            print(f"Early stopping after {patience} epochs without improvement.")
            completed = True
            break
        if epoch_index + 1 >= epochs:
            completed = True

    if completed and (output_dir / "best.pth").is_file():
        best_payload = load_checkpoint(output_dir / "best.pth")
        model.load_state_dict(best_payload["model_state"])
        print(
            "Running final full tile-level validation on the best checkpoint "
            f"over all {len(val_ds)} selected validation tiles.")
        final_val_loss, final_val_metrics = run_epoch(
            model, full_val_loader, criterion, device, amp=amp_enabled,
            channels_last=channels_last, phase="final_full_tile_validation",
            monitor_interval=args.monitor_interval)
        final_validation = {
            "checkpoint": str(output_dir / "best.pth"),
            "validation_kind": "tile-level-full-selected-validation-split",
            "validation_percent": float(data_cfg["val_percent"]),
            "validation_images": int(val_selection["selected_images"]),
            "validation_tiles": len(val_ds),
            "loss": final_val_loss,
            "metrics": final_val_metrics,
            "test_split_used": False,
        }
        _write_json_atomic(
            output_dir / "final_full_validation.json", final_validation)
        experiment_record["final_full_tile_validation"] = final_validation
        status["final_full_tile_validation"] = final_validation
    hardware_telemetry.stop()
    if completed:
        final_state = "COMPLETED"
    else:
        final_state = _control_action(control_path).upper()
        if final_state == "CANCEL":
            final_state = "CANCELLED"
        elif final_state == "RUN":
            final_state = "INTERRUPTED"
    status["state"] = final_state
    status["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    status["elapsed_seconds"] = time.time() - total_start
    _atomic_json(status_path, status)
    experiment_record["status"] = final_state
    experiment_record["finished_at"] = status["finished_at"]
    experiment_record["last_epoch"] = status.get("epoch", start_epoch)
    experiment_record["best_tile_validation_mean_defect_dice"] = best_metric
    _atomic_json(experiment_path, experiment_record)
    print(f"Finished {model_id} with state={final_state}; "
          f"best tile-validation pooled defect Dice={best_metric:.4f}")


if __name__ == "__main__":
    main()

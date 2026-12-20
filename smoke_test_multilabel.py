"""Profile one real-data CUDA train step for each four-channel architecture."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.models import MODEL_REGISTRY, build_multilabel_model
from src.multilabel_dataset import MultiLabelSteelTileDataset
from src.multilabel_loss import BCEWithDiceLoss
from src.utils import get_device, set_seed


def profile_model(config_path: str, device: str, repeats: int) -> dict:
    config = load_config(config_path)
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    model_id = model_cfg["id"]
    batch_size = int(train_cfg["batch_size"])

    train_ds = MultiLabelSteelTileDataset(
        resolve_path(data_cfg["tiles_csv"]), resolve_path(data_cfg["img_dir"]),
        resolve_path(data_cfg["multilabel_mask_dir"]), split="train",
        tile_size=int(data_cfg.get("tile_size", 256)),
        use_clahe=bool(data_cfg.get("use_clahe", True)), augment=True,
        normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
        image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
        image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)))
    val_ds = MultiLabelSteelTileDataset(
        resolve_path(data_cfg["tiles_csv"]), resolve_path(data_cfg["img_dir"]),
        resolve_path(data_cfg["multilabel_mask_dir"]), split="val",
        tile_size=int(data_cfg.get("tile_size", 256)),
        use_clahe=bool(data_cfg.get("use_clahe", True)), augment=False,
        normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
        image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
        image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)))
    train_images, train_targets = next(iter(DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, num_workers=0)))
    val_images, val_targets = next(iter(DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0)))

    model = build_multilabel_model(
        model_id, encoder_weights=model_cfg.get("encoder_weights", "imagenet"),
        gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", True))).to(device)
    channels_last = bool(train_cfg.get("channels_last", True))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = BCEWithDiceLoss(
        bce_weight=float(train_cfg.get("bce_weight", 1.0)),
        dice_weight=float(train_cfg.get("dice_weight", 1.0))).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)), foreach=False)
    amp_enabled = bool(train_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None
    train_images = train_images.to(
        device, non_blocking=True,
        memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    train_targets = train_targets.to(device, non_blocking=True)
    val_images = val_images.to(
        device, non_blocking=True,
        memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    val_targets = val_targets.to(device, non_blocking=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    train_times = []
    model.train()
    for iteration in range(repeats + 1):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(train_images)
            loss = criterion(logits, train_targets)
        batch_norm_layers = [
            layer for layer in model.modules()
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
            and layer.num_batches_tracked is not None
        ]
        counters_after_forward = (
            [int(layer.num_batches_tracked.item()) for layer in batch_norm_layers]
            if iteration == 0 else None)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if counters_after_forward is not None:
            counters_after_backward = [
                int(layer.num_batches_tracked.item()) for layer in batch_norm_layers]
            if counters_after_backward != counters_after_forward:
                raise RuntimeError(
                    f"{model_id} activation checkpointing updated BatchNorm "
                    "running counters during backward recomputation")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if iteration:
            train_times.append(elapsed)
    if not torch.isfinite(loss):
        raise RuntimeError(f"{model_id} produced a non-finite train loss")

    model.eval()
    val_times = []
    with torch.inference_mode():
        for _ in range(repeats):
            start = time.perf_counter()
            with torch.autocast(device_type="cuda", enabled=amp_enabled):
                val_logits = model(val_images)
                val_loss = criterion(val_logits, val_targets)
            torch.cuda.synchronize()
            val_times.append(time.perf_counter() - start)
    if not torch.isfinite(val_loss):
        raise RuntimeError(f"{model_id} produced a non-finite validation loss")

    train_steps = math.ceil(len(train_ds) / batch_size)
    val_steps = math.ceil(len(val_ds) / batch_size)
    seconds_per_train_batch = float(np.median(train_times))
    seconds_per_val_batch = float(np.median(val_times))
    estimated_epoch_gpu_seconds = (
        train_steps * seconds_per_train_batch + val_steps * seconds_per_val_batch)
    epochs = int(train_cfg.get("epochs", 40))
    patience = int(train_cfg.get("early_stopping_patience", 8))
    earliest_stop = min(epochs, patience + 1) if patience > 0 else epochs
    return {
        "status": "passed",
        "model_id": model_id,
        "name": MODEL_REGISTRY[model_id]["name"],
        "config": config_path,
        "device": torch.cuda.get_device_name(0),
        "train_dataset_tiles": len(train_ds),
        "validation_dataset_tiles": len(val_ds),
        "batch_size": batch_size,
        "gradient_accumulation_steps": int(
            train_cfg.get("gradient_accumulation_steps", 1)),
        "effective_batch_size": batch_size * int(
            train_cfg.get("gradient_accumulation_steps", 1)),
        "amp": amp_enabled,
        "gradient_checkpointing": bool(model_cfg.get("gradient_checkpointing", True)),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_step_seconds_median": seconds_per_train_batch,
        "validation_step_seconds_median": seconds_per_val_batch,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024 ** 3,
        "estimated_epoch_gpu_hours": estimated_epoch_gpu_seconds / 3600,
        "estimated_gpu_hours_until_earliest_early_stop": (
            estimated_epoch_gpu_seconds * earliest_stop * 1.3 / 3600),
        "estimated_gpu_hours_at_max_epochs": (
            estimated_epoch_gpu_seconds * epochs * 1.7 / 3600),
        "estimate_note": (
            "GPU compute estimate from repeated real-batch steps; 1.3x-1.7x "
            "allowance covers data loading/checkpoint overhead. Tile-level "
            "validation is included; full-image evaluation is separate."),
        "smoke_train_loss": float(loss.detach().item()),
        "smoke_validation_loss": float(val_loss.detach().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3,
                        help="Measured train and validation steps after one warm-up.")
    parser.add_argument("--output", default="outputs/multilabel/smoke_test_report.json")
    parser.add_argument("--configs", nargs="+", default=[
        "experiments/configs/M01_unetpp_resnet34.yaml",
        "experiments/configs/M02_unet_efficientnet_b0.yaml",
        "experiments/configs/M03_fpn_efficientnet_b0.yaml",
        "experiments/configs/M04_deeplabv3plus_resnet18.yaml",
    ])
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least one")
    device = get_device()
    if device != "cuda":
        raise RuntimeError("CUDA is required for the multi-model GPU smoke test")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda reports no usable CUDA device")

    results = []
    for config_path in args.configs:
        config = load_config(config_path)
        set_seed(int(config.get("training", {}).get("seed", 42)))
        torch.cuda.empty_cache()
        try:
            result = profile_model(config_path, device, args.repeats)
            print(json.dumps(result, indent=2))
        except torch.cuda.OutOfMemoryError as exc:
            result = {
                "status": "out_of_memory",
                "model_id": config.get("model", {}).get("id"),
                "config": config_path,
                "error": str(exc),
                "suggestion": (
                    "Reduce batch_size and raise gradient_accumulation_steps "
                    "to keep the effective batch size."),
            }
            print(json.dumps(result, indent=2))
        results.append(result)
        gc.collect()
        torch.cuda.empty_cache()

    report_path = resolve_path(args.output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"Saved profile report: {report_path}")
    if any(result["status"] != "passed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

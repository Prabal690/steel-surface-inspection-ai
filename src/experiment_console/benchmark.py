"""User-triggered, one-factor GPU benchmarking for the four-channel pipeline."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.experiment_console.config import resolve_experiment_config
from src.experiment_console.selection import select_split, tile_rows_for_selection


def build_variant_matrix(
    model_id: str,
    batch_sizes: list[int],
    worker_counts: list[int],
    checkpoint_modes: list[bool],
    amp_modes: list[bool],
    channels_last_modes: list[bool],
) -> list[dict[str, Any]]:
    if any(value < 1 for value in batch_sizes):
        raise ValueError("Benchmark batch sizes must be positive")
    if any(value < 0 for value in worker_counts):
        raise ValueError("Benchmark worker counts cannot be negative")
    config = resolve_experiment_config(model_id, {})
    train_cfg = config["training"]
    workers_default = int(config["data"]["num_workers"])
    baseline = {
        "batch_size": int(train_cfg["batch_size"]),
        "workers": workers_default,
        "gradient_checkpointing": bool(config["model"]["gradient_checkpointing"]),
        "amp": bool(train_cfg["amp"]),
        "channels_last": bool(train_cfg.get("channels_last", True)),
        "pin_memory": True,
        "persistent_workers": workers_default > 0,
    }
    candidates = [baseline]
    candidates.extend({**baseline, "batch_size": value} for value in batch_sizes)
    candidates.extend({**baseline, "gradient_checkpointing": value}
                      for value in checkpoint_modes)
    candidates.extend({**baseline, "workers": value,
                       "persistent_workers": value > 0}
                      for value in worker_counts)
    candidates.extend({**baseline, "amp": value} for value in amp_modes)
    candidates.extend({**baseline, "channels_last": value}
                      for value in channels_last_modes)
    candidates.extend({**baseline, "pin_memory": value}
                      for value in (False, True))
    for workers in set(worker_counts) | {workers_default}:
        if workers > 0:
            candidates.extend(
                {**baseline, "workers": workers, "persistent_workers": value}
                for value in (False, True))
    unique = []
    seen = set()
    for candidate in candidates:
        candidate = dict(candidate)
        candidate["workers"] = int(candidate["workers"])
        candidate["persistent_workers"] = bool(
            candidate["persistent_workers"] and candidate["workers"] > 0)
        key = tuple(candidate[name] for name in (
            "batch_size", "workers", "gradient_checkpointing", "amp",
            "channels_last", "pin_memory", "persistent_workers"))
        if key not in seen:
            seen.add(key)
            candidate["effective_batch_size"] = (
                candidate["batch_size"]
                * max(1, round(16 / candidate["batch_size"])))
            unique.append(candidate)
    return unique


def _gpu_utilization() -> float | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
    except subprocess.TimeoutExpired:
        return None
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.splitlines()[0].strip())
    except (IndexError, ValueError):
        return None


def run_gpu_benchmark(
    model_ids: list[str],
    *,
    batch_sizes: list[int],
    worker_counts: list[int],
    checkpoint_modes: list[bool],
    amp_modes: list[bool],
    channels_last_modes: list[bool],
    max_batches: int = 20,
    train_percent: float = 5.0,
    tile_shape: tuple[int, int] = (256, 256),
    output_path: str | Path | None = None,
) -> Path:
    """Run training-step forward/backward profiles; call only by explicit CLI request."""
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from src.experiment_console.config import resolve_experiment_config
    from src.experiment_console.selection import tile_rows_for_selection
    from src.models import build_multilabel_model
    from src.multilabel_dataset import MultiLabelSteelTileDataset
    from src.multilabel_loss import build_multilabel_loss

    if not torch.cuda.is_available():
        raise RuntimeError("GPU benchmark requires CUDA; no benchmark was executed")
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    device = torch.device("cuda")
    hardware = torch.cuda.get_device_properties(0)
    results: list[dict[str, Any]] = []
    for model_id in model_ids:
        config = resolve_experiment_config(model_id, {
            "train_percent": train_percent,
            "val_percent": min(train_percent, 100.0),
            "tile_shape": tile_shape,
        })
        data_cfg = config["data"]
        train_cfg = config["training"]
        model_cfg = config["model"]
        train_selection = select_split(
            data_cfg.get("splits_csv", "data/processed/splits.csv"),
            "train", train_percent, train_cfg["seed"],
            tuple(data_cfg["tile_shape"]), tuple(data_cfg["image_shape"]))
        val_selection = select_split(
            data_cfg.get("splits_csv", "data/processed/splits.csv"),
            "val", min(train_percent, 100.0),
            train_cfg["seed"], tuple(data_cfg["tile_shape"]),
            tuple(data_cfg["image_shape"]))
        train_rows = tile_rows_for_selection(
            data_cfg["tiles_csv"], train_selection, "train")
        val_rows = tile_rows_for_selection(data_cfg["tiles_csv"], val_selection, "val")
        image_dir = Path(data_cfg["img_dir"])
        mask_dir = Path(data_cfg["multilabel_mask_dir"])
        if not image_dir.is_absolute():
            image_dir = PROJECT_ROOT / image_dir
        if not mask_dir.is_absolute():
            mask_dir = PROJECT_ROOT / mask_dir
        train_ds = MultiLabelSteelTileDataset(
            data_cfg["tiles_csv"], image_dir, mask_dir, split="train",
            tile_size=tuple(data_cfg["tile_shape"]), use_clahe=data_cfg["use_clahe"],
            augment=False, normalize_imagenet=data_cfg.get("normalize_imagenet", True),
            image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)),
            rows=pd.DataFrame(train_rows))
        val_ds = MultiLabelSteelTileDataset(
            data_cfg["tiles_csv"], image_dir, mask_dir, split="val",
            tile_size=tuple(data_cfg["tile_shape"]), use_clahe=data_cfg["use_clahe"],
            augment=False, normalize_imagenet=data_cfg.get("normalize_imagenet", True),
            image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)),
            rows=pd.DataFrame(val_rows))
        matrix = build_variant_matrix(
            model_id, batch_sizes, worker_counts, checkpoint_modes,
            amp_modes, channels_last_modes)
        oom_batch_cap = None
        for variant_index, variant in enumerate(matrix, 1):
            row = {
                "model_id": model_id,
                "variant": variant_index,
                "status": "pending",
                "batch_size": variant["batch_size"],
                "effective_batch_size": variant["effective_batch_size"],
                "gradient_accumulation_steps": (
                    variant["effective_batch_size"] // variant["batch_size"]),
                "workers": variant["workers"],
                "gradient_checkpointing": variant["gradient_checkpointing"],
                "amp": variant["amp"],
                "channels_last": variant["channels_last"],
                "pin_memory": variant["pin_memory"],
                "persistent_workers": variant["persistent_workers"],
                "tile_shape": list(data_cfg["tile_shape"]),
            }
            if oom_batch_cap is not None and variant["batch_size"] > oom_batch_cap:
                row.update({
                    "status": "skipped_after_oom",
                    "reason": f"batch size exceeded safe observed cap {oom_batch_cap}",
                })
                results.append(row)
                print(f"{model_id} profile {variant_index}/{len(matrix)} skipped after OOM")
                continue
            train_loader = DataLoader(
                train_ds, batch_size=variant["batch_size"], shuffle=True,
                num_workers=variant["workers"], pin_memory=variant["pin_memory"],
                persistent_workers=variant["persistent_workers"],
            )
            val_loader = DataLoader(
                val_ds, batch_size=variant["batch_size"], shuffle=False,
                num_workers=variant["workers"], pin_memory=variant["pin_memory"],
                persistent_workers=variant["persistent_workers"],
            )
            model = build_multilabel_model(
                model_id, encoder_weights=None,
                gradient_checkpointing=variant["gradient_checkpointing"]).to(device)
            if variant["channels_last"]:
                model = model.to(memory_format=torch.channels_last)
            criterion = build_multilabel_loss(
                train_cfg["loss"],
                bce_weight=float(train_cfg.get("bce_weight", 1.0)),
                dice_weight=float(train_cfg.get("dice_weight", 1.0)),
            ).to(device)
            torch.cuda.reset_peak_memory_stats(device)
            load_seconds = 0.0
            warmup_load_seconds = 0.0
            train_seconds = 0.0
            train_samples = 0
            val_seconds = 0.0
            val_samples = 0
            gpu_utilization_samples = []
            iterator = None
            try:
                model.train()
                iterator = iter(train_loader)
                for step in range(max_batches + 1):
                    load_start = time.perf_counter()
                    try:
                        images, targets = next(iterator)
                    except StopIteration:
                        iterator = iter(train_loader)
                        images, targets = next(iterator)
                    batch_load_seconds = time.perf_counter() - load_start
                    load_seconds += batch_load_seconds
                    images = images.to(device, non_blocking=variant["pin_memory"])
                    targets = targets.to(device, non_blocking=variant["pin_memory"])
                    if variant["channels_last"]:
                        images = images.contiguous(memory_format=torch.channels_last)
                    if step == 0:
                        warmup_load_seconds = batch_load_seconds
                        with torch.autocast(device_type="cuda", enabled=variant["amp"]):
                            loss = criterion(model(images), targets)
                        (loss / row["gradient_accumulation_steps"]).backward()
                        model.zero_grad(set_to_none=True)
                        torch.cuda.synchronize(device)
                        continue
                    start = time.perf_counter()
                    with torch.autocast(device_type="cuda", enabled=variant["amp"]):
                        loss = criterion(model(images), targets)
                    (loss / row["gradient_accumulation_steps"]).backward()
                    if (step % row["gradient_accumulation_steps"] == 0
                            or step == max_batches):
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    if step % 5 == 0:
                        utilization = _gpu_utilization()
                        if utilization is not None:
                            gpu_utilization_samples.append(utilization)
                    train_seconds += time.perf_counter() - start
                    train_samples += len(images)
                model.eval()
                val_start = time.perf_counter()
                with torch.inference_mode():
                    for step, (images, _) in enumerate(val_loader):
                        if step >= max_batches:
                            break
                        images = images.to(device, non_blocking=variant["pin_memory"])
                        if variant["channels_last"]:
                            images = images.contiguous(memory_format=torch.channels_last)
                        with torch.autocast(device_type="cuda", enabled=variant["amp"]):
                            model(images)
                        val_samples += len(images)
                torch.cuda.synchronize(device)
                val_seconds = time.perf_counter() - val_start
                row.update({
                    "status": "passed",
                    "data_loading_seconds_per_batch": load_seconds / (max_batches + 1),
                    "forward_backward_seconds_per_batch": train_seconds / max_batches,
                    "train_samples_per_second": train_samples / max(train_seconds, 1e-9),
                    "end_to_end_samples_per_second": train_samples / max(
                        train_seconds + load_seconds - warmup_load_seconds, 1e-9),
                    "validation_samples_per_second": val_samples / max(val_seconds, 1e-9),
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
                    "gpu_utilization_percent": (
                        sum(gpu_utilization_samples) / len(gpu_utilization_samples)
                        if gpu_utilization_samples else _gpu_utilization()),
                    "measured_batches": max_batches,
                    "safe_vram_headroom": (
                        torch.cuda.max_memory_reserved(device)
                        <= hardware.total_memory * 0.85),
                    "estimated_epoch_hours": (
                        train_selection["selected_tiles"]
                        / max(train_samples / max(train_seconds, 1e-9), 1e-9)
                        + val_selection["selected_tiles"]
                        / max(val_samples / max(val_seconds, 1e-9), 1e-9)
                    ) / 3600,
                    "note": "Forward/backward only; no optimizer.step or model-weight update.",
                })
            except torch.cuda.OutOfMemoryError as exc:
                oom_batch_cap = min(
                    variant["batch_size"],
                    oom_batch_cap if oom_batch_cap is not None else variant["batch_size"])
                row.update({
                    "status": "out_of_memory",
                    "error": str(exc).splitlines()[0],
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024 ** 3,
                })
            finally:
                del iterator
                for loader in (train_loader, val_loader):
                    loader_iterator = getattr(loader, "_iterator", None)
                    if loader_iterator is not None:
                        loader_iterator._shutdown_workers()
                del model, criterion, train_loader, val_loader
                torch.cuda.empty_cache()
            results.append(row)
            print(f"{model_id} profile {variant_index}/{len(matrix)} "
                  f"batch={variant['batch_size']} workers={variant['workers']} "
                  f"status={row['status']}")

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": hardware.name,
        "total_vram_gib": hardware.total_memory / 1024 ** 3,
        "train_percent_for_profile": train_percent,
        "tile_shape": list(tile_shape),
        "max_batches_per_variant": max_batches,
        "models": model_ids,
        "results": results,
        "optimizer_updates_performed": False,
        "test_split_used": False,
    }
    if output_path is None:
        output_path = (PROJECT_ROOT / "outputs" / "benchmarks" /
                       f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination

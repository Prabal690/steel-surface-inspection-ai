"""Explicit data-pipeline versus fixed-GPU throughput profiling."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def classify_pipeline(
    *,
    data_wait_seconds_per_batch: float,
    gpu_compute_seconds_per_batch: float,
    mean_gpu_utilization_percent: float | None,
) -> dict[str, Any]:
    total = max(data_wait_seconds_per_batch + gpu_compute_seconds_per_batch, 1e-12)
    wait_fraction = data_wait_seconds_per_batch / total
    data_bound = (
        data_wait_seconds_per_batch > gpu_compute_seconds_per_batch * 0.20
        and (mean_gpu_utilization_percent is None
             or mean_gpu_utilization_percent < 75.0)
    )
    return {
        "verdict": "data-bound" if data_bound else "GPU-bound",
        "data_wait_fraction": wait_fraction,
        "decision_rule": (
            "data-bound when loader wait exceeds 20% of measured GPU compute "
            "time per batch and mean sampled GPU utilization is below 75%; "
            "otherwise GPU-bound"),
    }


def _selected_datasets(model_id: str, train_percent: float, val_percent: float):
    import pandas as pd

    from src.config import PROJECT_ROOT
    from src.experiment_console.config import resolve_experiment_config
    from src.experiment_console.selection import (
        select_split,
        tile_rows_for_selection,
    )
    from src.experiment_console.empty_tiles import (
        EmptyTileEpochSampler,
        inspect_training_tiles,
        load_hard_negative_weights,
    )
    from src.experiment_console.tile_cache import current_cache_path
    from src.multilabel_dataset import MultiLabelSteelTileDataset

    config = resolve_experiment_config(model_id, {
        "train_percent": train_percent,
        "val_percent": val_percent,
    })
    data = config["data"]
    training = config["training"]
    split_file = data.get("splits_csv", "data/processed/splits.csv")
    train_selection = select_split(
        split_file, "train", train_percent, int(training["seed"]),
        tuple(data["tile_shape"]), tuple(data["image_shape"]))
    validation_selection = select_split(
        split_file, "val", val_percent, int(training["seed"]),
        tuple(data["tile_shape"]), tuple(data["image_shape"]))
    train_rows = tile_rows_for_selection(
        data["tiles_csv"], train_selection, "train")
    val_rows = tile_rows_for_selection(data["tiles_csv"], validation_selection, "val")
    cache_dir = current_cache_path(config)

    def absolute(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

    tile_stats = inspect_training_tiles(
        train_rows, absolute(data["multilabel_mask_dir"]),
        tuple(data["tile_shape"]), cache_dir=cache_dir)
    if not tile_stats["pixel_conservation_passed"]:
        raise RuntimeError(f"{model_id} profile data failed mask conservation")
    sampler = EmptyTileEpochSampler(
        tile_stats["empty_flags"], float(training.get("empty_fraction", 0.15)),
        int(training["seed"]),
        hard_negative_weights=load_hard_negative_weights(
            training.get("hard_negative_weights"), train_rows))

    shared = {
        "tile_size": tuple(data["tile_shape"]),
        "normalize_imagenet": data.get("normalize_imagenet", True),
        "image_mean": data.get("image_mean", (0.485, 0.456, 0.406)),
        "image_std": data.get("image_std", (0.229, 0.224, 0.225)),
    }
    train_dataset = MultiLabelSteelTileDataset(
        data["tiles_csv"], absolute(data["img_dir"]),
        absolute(data["multilabel_mask_dir"]), split="train",
        use_clahe=bool(data["use_clahe"]),
        augment=training["augmentation"] != "none",
        aug_strength=training["augmentation"], rows=pd.DataFrame(train_rows),
        cache_dir=cache_dir, **shared)
    val_dataset = MultiLabelSteelTileDataset(
        data["tiles_csv"], absolute(data["img_dir"]),
        absolute(data["multilabel_mask_dir"]), split="val",
        use_clahe=bool(data["use_clahe"]), augment=False,
        rows=pd.DataFrame(val_rows), cache_dir=cache_dir, **shared)
    return (
        config, train_dataset, val_dataset, train_selection,
        validation_selection, sampler)


def _profile_step(
    torch, model, batch, optimizer, scaler, config, device, *,
    accumulation_steps: int,
    optimizer_update: bool,
):
    images, targets = batch
    h2d_start = torch.cuda.Event(enable_timing=True)
    h2d_end = torch.cuda.Event(enable_timing=True)
    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)
    backward_start = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    optimizer_start = torch.cuda.Event(enable_timing=True)
    optimizer_end = torch.cuda.Event(enable_timing=True)
    h2d_start.record()
    images = images.to(
        device, non_blocking=True, memory_format=torch.channels_last)
    targets = targets.to(device, non_blocking=True)
    h2d_end.record()
    forward_start.record()
    with torch.autocast(device_type="cuda", enabled=True):
        loss = config["criterion"](model(images), targets) / accumulation_steps
    forward_end.record()
    backward_start.record()
    scaler.scale(loss).backward()
    backward_end.record()
    if optimizer_update:
        optimizer_start.record()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer_end.record()
        optimizer.zero_grad(set_to_none=True)
    return {
        "samples": len(images),
        "events": {
            "h2d": (h2d_start, h2d_end),
            "forward": (forward_start, forward_end),
            "backward": (backward_start, backward_end),
            "optimizer": (
                (optimizer_start, optimizer_end) if optimizer_update else None),
        },
    }


def _resolve_profile_timings(torch, measurements: list[dict[str, Any]]) -> None:
    for row in measurements:
        for name, pair in row.pop("events").items():
            row[f"{name}_seconds"] = (
                pair[0].elapsed_time(pair[1]) / 1000 if pair is not None else 0.0)


def run_pipeline_profile(
    model_ids: list[str],
    *,
    train_percent: float = 5.0,
    val_percent: float = 10.0,
    batches: int = 20,
    workers: int | None = None,
    output_root: str | Path | None = None,
) -> Path:
    """Measure CPU-loader and already-resident GPU training-step throughput."""
    import torch
    from torch.utils.data import DataLoader

    from src.config import PROJECT_ROOT
    from src.experiment_console.telemetry import HardwareTelemetry
    from src.models import build_multilabel_model
    from src.multilabel_loss import build_multilabel_loss

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no profiler was executed")
    if batches < 1:
        raise ValueError("batches must be positive")
    destination = Path(output_root or PROJECT_ROOT / "outputs" / "profiling")
    destination.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    results = []
    telemetry = HardwareTelemetry(
        destination / f"{run_id}_hardware_stats.json", interval_seconds=1.0)
    with telemetry:
        for model_id in model_ids:
            telemetry_sample_start = len(telemetry.samples)
            (config, train_dataset, _, train_selection, val_selection,
             train_sampler) = (
                _selected_datasets(model_id, train_percent, val_percent))
            training = config["training"]
            worker_count = (
                int(config["data"]["num_workers"]) if workers is None else workers)
            if worker_count < 0:
                raise ValueError("workers cannot be negative")
            loader_options: dict[str, Any] = {
                "batch_size": int(training["batch_size"]),
                "sampler": train_sampler,
                "shuffle": False,
                "num_workers": worker_count,
                "pin_memory": True,
                "persistent_workers": worker_count > 0,
            }
            if worker_count > 0:
                loader_options["prefetch_factor"] = int(
                    training.get("prefetch_factor", 2))
            loader = DataLoader(train_dataset, **loader_options)
            device = torch.device("cuda")
            model = build_multilabel_model(
                model_id, encoder_weights=None,
                gradient_checkpointing=bool(config["model"]["gradient_checkpointing"])
            ).to(device).to(memory_format=torch.channels_last)
            criterion = build_multilabel_loss(
                training["loss"],
                bce_weight=float(training.get("bce_weight", 1.0)),
                dice_weight=float(training.get("dice_weight", 1.0))).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=float(training["lr"]),
                weight_decay=float(training.get("weight_decay", 1e-4)),
                foreach=False)
            scaler = torch.amp.GradScaler("cuda", enabled=True)
            accumulation = int(training["gradient_accumulation_steps"])
            measured = []
            wait_seconds = []
            train_sampler.set_epoch(0)
            iterator = iter(loader)
            fixed = None
            fixed_gpu_batch = None
            try:
                warmup_batches = max(
                    accumulation,
                    ((3 + accumulation - 1) // accumulation) * accumulation)
                measured_batches = (
                    (batches + accumulation - 1) // accumulation) * accumulation
                optimizer.zero_grad(set_to_none=True)
                end_to_end_start = None
                for index in range(warmup_batches + measured_batches):
                    if index == warmup_batches:
                        torch.cuda.synchronize(device)
                        end_to_end_start = time.perf_counter()
                    before_load = time.perf_counter()
                    batch = next(iterator)
                    wait = time.perf_counter() - before_load
                    result = _profile_step(
                        torch, model, batch, optimizer, scaler,
                        {"criterion": criterion}, device,
                        accumulation_steps=accumulation,
                        optimizer_update=(index + 1) % accumulation == 0)
                    if index >= warmup_batches:
                        measured.append(result)
                        wait_seconds.append(wait)
                torch.cuda.synchronize(device)
                end_to_end_seconds = (
                    time.perf_counter() - end_to_end_start
                    if end_to_end_start is not None else 0.0)
                _resolve_profile_timings(torch, measured)

                fixed_iterator = iter(loader)
                fixed = next(fixed_iterator)
                fixed_shutdown = getattr(fixed_iterator, "_shutdown_workers", None)
                if fixed_shutdown is not None:
                    fixed_shutdown()
                fixed_gpu_batch = (
                    fixed[0].to(device, non_blocking=True,
                                memory_format=torch.channels_last),
                    fixed[1].to(device, non_blocking=True),
                )
                fixed_measurements = []
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                fixed_start = None
                for index in range(warmup_batches + measured_batches):
                    if index == warmup_batches:
                        torch.cuda.synchronize(device)
                        fixed_start = time.perf_counter()
                    result = _profile_step(
                        torch, model, fixed_gpu_batch, optimizer, scaler,
                        {"criterion": criterion}, device,
                        accumulation_steps=accumulation,
                        optimizer_update=(index + 1) % accumulation == 0)
                    if index >= warmup_batches:
                        fixed_measurements.append(result)
                torch.cuda.synchronize(device)
                fixed_seconds = (
                    time.perf_counter() - fixed_start
                    if fixed_start is not None else 0.0)
                _resolve_profile_timings(torch, fixed_measurements)
            finally:
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
                del fixed_gpu_batch, fixed
                del model, optimizer, criterion, scaler, loader
                torch.cuda.empty_cache()

            loader_wait = sum(wait_seconds) / len(wait_seconds)
            gpu_compute = sum(
                row["forward_seconds"] + row["backward_seconds"]
                + row["optimizer_seconds"] for row in measured
            ) / len(measured)
            utilization = [row["gpu_utilization_percent"]
                           for row in telemetry.samples[telemetry_sample_start:]
                           if row.get("gpu_utilization_percent") is not None]
            mean_utilization = (
                sum(utilization) / len(utilization) if utilization else None)
            verdict = classify_pipeline(
                data_wait_seconds_per_batch=loader_wait,
                gpu_compute_seconds_per_batch=gpu_compute,
                mean_gpu_utilization_percent=mean_utilization)
            results.append({
                "model_id": model_id,
                "status": "measured",
                "train_selected_tiles": len(train_dataset),
                "train_tiles_per_profile_epoch": len(train_sampler),
                "empty_fraction": float(training.get("empty_fraction", 0.15)),
                "defect_tiles": train_sampler.selection["defect_tile_count"],
                "empty_sampled": train_sampler.selection["empty_sampled"],
                "empty_available": train_sampler.selection["empty_available"],
                "train_selected_images": train_selection["selected_images"],
                "validation_selected_images": val_selection["selected_images"],
                "batch_size": int(training["batch_size"]),
                "workers": worker_count,
                "loader_wait_seconds_per_batch": loader_wait,
                "h2d_seconds_per_batch": sum(
                    row["h2d_seconds"] for row in measured) / len(measured),
                "forward_seconds_per_batch": sum(
                    row["forward_seconds"] for row in measured) / len(measured),
                "backward_seconds_per_batch": sum(
                    row["backward_seconds"] for row in measured) / len(measured),
                "optimizer_seconds_per_batch": sum(
                    row["optimizer_seconds"] for row in measured) / len(measured),
                "gpu_compute_seconds_per_batch": gpu_compute,
                "dataloader_samples_per_second": (
                    sum(row["samples"] for row in measured)
                    / max(end_to_end_seconds, 1e-9)),
                "fixed_gpu_samples_per_second": (
                    sum(row["samples"] for row in fixed_measurements)
                    / max(fixed_seconds, 1e-9)),
                "dataloader_wall_seconds": end_to_end_seconds,
                "fixed_gpu_wall_seconds": fixed_seconds,
                "mean_gpu_utilization_percent": mean_utilization,
                "gpu_utilization_sample_count": len(utilization),
                **verdict,
            })
    report_path = destination / f"{run_id}_profile_report.json"
    report_path.write_text(json.dumps({
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "models": results,
        "hardware_telemetry": telemetry.summary(),
        "hardware_stats_path": str(
            destination / f"{run_id}_hardware_stats.json"),
        "test_split_used": False,
    }, indent=2), encoding="utf-8")
    return report_path

"""Explicit GPU throughput optimization and per-model recommendations."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT

INITIAL_BATCH_SIZES = (2, 4, 8, 12, 16, 24, 32)
EXTENDED_BATCH_SIZES = (48, 64, 96, 128, 192, 256, 384, 512)
SETTING_KEYS = (
    "batch_size",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "workers",
    "pin_memory",
    "persistent_workers",
    "prefetch_factor",
    "amp",
    "channels_last",
    "cudnn_benchmark",
    "optimizer",
)


def build_batch_size_sweep(max_batch_size: int = 32) -> list[int]:
    if isinstance(max_batch_size, bool) or int(max_batch_size) < 2:
        raise ValueError("max_batch_size must be at least 2")
    ceiling = int(max_batch_size)
    sizes = [size for size in INITIAL_BATCH_SIZES + EXTENDED_BATCH_SIZES
             if size <= ceiling]
    if ceiling > INITIAL_BATCH_SIZES[-1] and ceiling not in sizes:
        sizes.append(ceiling)
    return sorted(set(sizes))


def make_profile_settings(
    original: dict[str, Any],
    batch_size: int,
    target_effective_batch_size: int,
    *,
    gradient_checkpointing: bool | None = None,
) -> dict[str, Any]:
    if batch_size < 1 or target_effective_batch_size < 1:
        raise ValueError("Batch sizes must be positive")
    accumulation = max(1, round(target_effective_batch_size / batch_size))
    settings = dict(original)
    settings.update({
        "batch_size": int(batch_size),
        "gradient_accumulation_steps": int(accumulation),
    })
    if gradient_checkpointing is not None:
        settings["gradient_checkpointing"] = bool(gradient_checkpointing)
    settings["effective_batch_size"] = batch_size * accumulation
    settings["effective_batch_changed"] = (
        settings["effective_batch_size"] != target_effective_batch_size)
    settings["physical_batch_changed"] = batch_size != int(original["batch_size"])
    return settings


def stable_profiles(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for profile in profiles:
        throughput = profile.get("end_to_end_samples_per_second")
        if (profile.get("status") == "passed"
                and profile.get("safe_vram_headroom") is True
                and isinstance(throughput, (int, float))
                and math.isfinite(float(throughput))
                and throughput > 0):
            result.append(profile)
    return result


def select_fastest_stable_profile(
    profiles: list[dict[str, Any]],
) -> dict[str, Any]:
    safe = stable_profiles(profiles)
    if not safe:
        raise ValueError("No profile completed with the requested VRAM headroom")
    return max(safe, key=lambda profile: profile["end_to_end_samples_per_second"])


def optimization_summary(
    model_id: str,
    original: dict[str, Any],
    recommended: dict[str, Any] | None,
    profiles: list[dict[str, Any]],
    *,
    full_train_tiles: int,
    full_validation_tiles: int,
    epochs: int,
    full_train_tiles_before_empty_sampling: int | None = None,
    empty_fraction: float = 0.15,
) -> dict[str, Any]:
    baseline = next((row for row in profiles if row.get("phase") == "original"), None)
    baseline_throughput = (
        baseline.get("end_to_end_samples_per_second") if baseline else None)
    baseline_val_throughput = (
        baseline.get("validation_samples_per_second") if baseline else None)
    optimized_throughput = (
        recommended.get("end_to_end_samples_per_second") if recommended else None)
    optimized_val_throughput = (
        recommended.get("validation_samples_per_second") if recommended else None)

    def full_epoch_seconds(train_rate: Any, val_rate: Any) -> float | None:
        if not train_rate or not val_rate:
            return None
        measured = (
            full_train_tiles / float(train_rate)
            + full_validation_tiles / float(val_rate))
        return measured * 1.3

    baseline_epoch = full_epoch_seconds(
        baseline_throughput, baseline_val_throughput)
    optimized_epoch = full_epoch_seconds(
        optimized_throughput, optimized_val_throughput)
    speedup = (
        float(optimized_throughput) / float(baseline_throughput)
        if optimized_throughput and baseline_throughput else None)
    return {
        "model_id": model_id,
        "status": "recommended" if recommended else "no_safe_configuration",
        "original_settings": original,
        "recommended_settings": recommended.get("settings") if recommended else None,
        "original_end_to_end_samples_per_second": baseline_throughput,
        "optimized_end_to_end_samples_per_second": optimized_throughput,
        "speedup_factor": speedup,
        "original_peak_allocated_gib": (
            baseline.get("peak_allocated_gib") if baseline else None),
        "original_peak_reserved_gib": (
            baseline.get("peak_reserved_gib") if baseline else None),
        "optimized_peak_allocated_gib": (
            recommended.get("peak_allocated_gib") if recommended else None),
        "optimized_peak_reserved_gib": (
            recommended.get("peak_reserved_gib") if recommended else None),
        "optimized_optimizer_state_gib": (
            recommended.get("optimizer_state_gib") if recommended else None),
        "original_pipeline_verdict": (
            baseline.get("pipeline_verdict") if baseline else None),
        "optimized_pipeline_verdict": (
            recommended.get("pipeline_verdict") if recommended else None),
        "original_data_wait_seconds_per_batch": (
            baseline.get("data_loading_seconds_per_batch") if baseline else None),
        "optimized_data_wait_seconds_per_batch": (
            recommended.get("data_loading_seconds_per_batch")
            if recommended else None),
        "original_gpu_compute_seconds_per_batch": (
            baseline.get("gpu_compute_seconds_per_batch") if baseline else None),
        "optimized_gpu_compute_seconds_per_batch": (
            recommended.get("gpu_compute_seconds_per_batch")
            if recommended else None),
        "optimized_gpu_utilization_percent": (
            recommended.get("gpu_utilization_percent") if recommended else None),
        "full_train_tiles": full_train_tiles,
        "full_train_tiles_before_empty_sampling": (
            full_train_tiles if full_train_tiles_before_empty_sampling is None
            else full_train_tiles_before_empty_sampling),
        "empty_fraction": empty_fraction,
        "full_validation_tiles": full_validation_tiles,
        "original_estimated_seconds_per_epoch": baseline_epoch,
        "optimized_estimated_seconds_per_epoch": optimized_epoch,
        "original_estimated_total_hours": (
            baseline_epoch * epochs / 3600 if baseline_epoch is not None else None),
        "revised_training_duration_hours": (
            optimized_epoch * epochs / 3600 if optimized_epoch is not None else None),
        "estimated_epochs": epochs,
        "duration_overhead_factor": 1.3,
        "optimizer_updates_performed_on_temporary_model": True,
        "test_split_used": False,
    }


def recommendation_path(model_id: str,
                        root: str | Path = PROJECT_ROOT) -> Path:
    return Path(root) / "outputs" / "optimization" / "recommendations" / (
        f"{model_id.upper()}.yaml")


def load_recommended_settings(
    model_id: str, root: str | Path = PROJECT_ROOT
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = recommendation_path(model_id, root)
    if not path.is_file():
        raise FileNotFoundError(
            f"No optimized settings for {model_id} at {path}. "
            f"Run `python console.py optimize --model {model_id}` first.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if document.get("model_id") != model_id.upper():
        raise ValueError(f"Optimized settings in {path} do not match {model_id}")
    settings = document.get("settings")
    if not isinstance(settings, dict):
        raise ValueError(f"Optimized settings file has no settings mapping: {path}")
    return settings, document


def save_recommendation(
    model_id: str,
    settings: dict[str, Any],
    metrics: dict[str, Any],
    *,
    original_settings: dict[str, Any],
    root: str | Path = PROJECT_ROOT,
) -> Path:
    path = recommendation_path(model_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "model_id": model_id.upper(),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "settings": {key: settings[key] for key in SETTING_KEYS},
        "original_settings": original_settings,
        "metrics": metrics,
        "optimization_behavior_changes": {
            "physical_batch_changed": (
                settings["batch_size"] != original_settings["batch_size"]),
            "effective_batch_changed": (
                settings["effective_batch_size"]
                != original_settings["effective_batch_size"]),
            "effective_batch_size": settings["effective_batch_size"],
            "original_effective_batch_size": original_settings["effective_batch_size"],
            "note": (
                "Changing physical micro-batch size can change BatchNorm and "
                "gradient-noise behavior even when effective batch is preserved."),
        },
        "optimizer_updates_performed_on_temporary_model": True,
        "test_split_used": False,
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=False),
        encoding="utf-8")
    os.replace(temporary, path)
    return path


def write_optimization_report(
    report: dict[str, Any], root: str | Path = PROJECT_ROOT
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = Path(root) / "outputs" / "optimization" / "reports" / timestamp
    directory.mkdir(parents=True, exist_ok=False)
    json_path = directory / "optimization_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = report["models"]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "optimization_report.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return json_path


def _settings_key(settings: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(settings.get(key) for key in SETTING_KEYS)


def _settings_from_config(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    workers = int(config["data"]["num_workers"])
    settings = {
        "batch_size": int(training["batch_size"]),
        "gradient_accumulation_steps": int(
            training["gradient_accumulation_steps"]),
        "gradient_checkpointing": bool(
            config["model"]["gradient_checkpointing"]),
        "workers": workers,
        "pin_memory": bool(training.get("pin_memory", True)),
        "persistent_workers": bool(
            training.get("persistent_workers", workers > 0)) and workers > 0,
        "prefetch_factor": int(training.get("prefetch_factor", 2)) if workers else 1,
        "amp": bool(training.get("amp", True)),
        "channels_last": bool(training.get("channels_last", True)),
        "cudnn_benchmark": bool(training.get("cudnn_benchmark", False)),
        "optimizer": str(training["optimizer"]),
    }
    settings["effective_batch_size"] = (
        settings["batch_size"] * settings["gradient_accumulation_steps"])
    settings["effective_batch_changed"] = False
    settings["physical_batch_changed"] = False
    return settings


def _normalize_settings(settings: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(settings)
    normalized["workers"] = int(normalized["workers"])
    if normalized["workers"] == 0:
        normalized["persistent_workers"] = False
        normalized["prefetch_factor"] = 1
    else:
        normalized["persistent_workers"] = bool(normalized["persistent_workers"])
        normalized["prefetch_factor"] = int(normalized["prefetch_factor"])
    normalized["pin_memory"] = bool(normalized["pin_memory"])
    normalized["amp"] = bool(normalized["amp"])
    normalized["channels_last"] = bool(normalized["channels_last"])
    normalized["cudnn_benchmark"] = bool(normalized["cudnn_benchmark"])
    return normalized


def _measure_profile(
    model_id: str,
    config: dict[str, Any],
    train_dataset: Any,
    validation_dataset: Any,
    train_sampler: Any,
    settings: dict[str, Any],
    *,
    max_batches: int,
    headroom_fraction: float,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from src.experiment_console.benchmark import _gpu_utilization
    from src.experiment_console.profiling import classify_pipeline
    from src.models import build_multilabel_model
    from src.multilabel_loss import build_multilabel_loss

    settings = _normalize_settings(settings)
    device = torch.device("cuda")
    total_memory = torch.cuda.get_device_properties(device).total_memory
    free_before, _ = torch.cuda.mem_get_info(device)
    profile = {
        "model_id": model_id,
        "settings": settings,
        "batch_size": settings["batch_size"],
        "effective_batch_size": settings["effective_batch_size"],
        "gradient_accumulation_steps": settings["gradient_accumulation_steps"],
        "gradient_checkpointing": settings["gradient_checkpointing"],
        "workers": settings["workers"],
        "pin_memory": settings["pin_memory"],
        "persistent_workers": settings["persistent_workers"],
        "prefetch_factor": settings["prefetch_factor"],
        "amp": settings["amp"],
        "channels_last": settings["channels_last"],
        "optimizer": settings["optimizer"],
        "tile_shape": list(config["data"]["tile_shape"]),
        "train_percent": float(config["data"]["train_percent"]),
        "validation_percent": float(config["data"]["val_percent"]),
        "empty_fraction": float(config["training"].get("empty_fraction", 0.15)),
        "gpu_name": torch.cuda.get_device_properties(device).name,
        "gpu_total_gib": total_memory / 1024 ** 3,
        "gpu_free_before_gib": free_before / 1024 ** 3,
        "headroom_target_fraction": headroom_fraction,
        "status": "pending",
        "optimizer_updates_performed": True,
        "saved_model_weights": False,
        "test_split_used": False,
    }
    model = optimizer = criterion = scaler = None
    train_loader = validation_loader = None
    train_iterator = validation_iterator = None
    images = targets = loss = None
    old_cudnn_benchmark = torch.backends.cudnn.benchmark
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        seed = int(config["training"]["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        data_config = config["data"]
        training_config = config["training"]
        generator = torch.Generator().manual_seed(int(training_config["seed"]))
        loader_options: dict[str, Any] = {
            "num_workers": settings["workers"],
            "pin_memory": settings["pin_memory"],
            "persistent_workers": settings["persistent_workers"],
            "generator": generator,
        }
        if settings["workers"] > 0:
            loader_options["prefetch_factor"] = settings["prefetch_factor"]
        train_loader = DataLoader(
            train_dataset, batch_size=settings["batch_size"],
            sampler=train_sampler, shuffle=False, drop_last=False,
            **loader_options)
        validation_loader = DataLoader(
            validation_dataset, batch_size=settings["batch_size"],
            shuffle=False, drop_last=False, **loader_options)
        torch.cuda.reset_peak_memory_stats(device)
        model = build_multilabel_model(
            model_id, encoder_weights=None,
            gradient_checkpointing=settings["gradient_checkpointing"]).to(device)
        if settings["channels_last"]:
            model = model.to(memory_format=torch.channels_last)
        criterion = build_multilabel_loss(
            training_config["loss"],
            bce_weight=float(training_config.get("bce_weight", 1.0)),
            dice_weight=float(training_config.get("dice_weight", 1.0)),
        ).to(device)
        optimizer_options = {
            "lr": float(training_config["lr"]),
            "weight_decay": float(training_config.get("weight_decay", 1e-4)),
        }
        if settings["optimizer"] == "AdamW":
            optimizer = torch.optim.AdamW(
                model.parameters(), foreach=False, **optimizer_options)
        elif settings["optimizer"] == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), **optimizer_options)
        else:
            optimizer = torch.optim.SGD(
                model.parameters(),
                momentum=float(training_config.get("momentum", 0.9)),
                **optimizer_options)
        scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"])
        accumulation = settings["gradient_accumulation_steps"]
        optimizer.zero_grad(set_to_none=True)
        train_iterator = iter(train_loader)

        def next_train_batch():
            nonlocal train_iterator
            try:
                return next(train_iterator)
            except StopIteration:
                train_iterator = iter(train_loader)
                return next(train_iterator)

        utilization_samples = []
        compute_event_pairs = []

        def run_training_batches(count: int, measured: bool) -> tuple[float, int]:
            loader_wait = 0.0
            samples = 0
            optimizer.zero_grad(set_to_none=True)
            for index in range(count):
                load_start = time.perf_counter()
                images, targets = next_train_batch()
                loader_wait += time.perf_counter() - load_start
                images = images.to(
                    device, non_blocking=settings["pin_memory"],
                    memory_format=(torch.channels_last
                                   if settings["channels_last"] else torch.contiguous_format))
                targets = targets.to(device, non_blocking=settings["pin_memory"])
                forward_start = forward_end = None
                backward_start = backward_end = None
                with torch.autocast(device_type="cuda", enabled=settings["amp"]):
                    if measured:
                        forward_start = torch.cuda.Event(enable_timing=True)
                        forward_end = torch.cuda.Event(enable_timing=True)
                        forward_start.record()
                    loss = criterion(model(images), targets)
                    if measured:
                        forward_end.record()
                        backward_start = torch.cuda.Event(enable_timing=True)
                        backward_end = torch.cuda.Event(enable_timing=True)
                        backward_start.record()
                scaler.scale(loss / accumulation).backward()
                if measured:
                    backward_end.record()
                    compute_event_pairs.append((forward_start, forward_end))
                    compute_event_pairs.append((backward_start, backward_end))
                if (index + 1) % accumulation == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        float(training_config.get("grad_clip", 1.0)))
                    optimizer_start = optimizer_end = None
                    if measured:
                        optimizer_start = torch.cuda.Event(enable_timing=True)
                        optimizer_end = torch.cuda.Event(enable_timing=True)
                        optimizer_start.record()
                    scaler.step(optimizer)
                    scaler.update()
                    if measured:
                        optimizer_end.record()
                        compute_event_pairs.append((optimizer_start, optimizer_end))
                    optimizer.zero_grad(set_to_none=True)
                samples += len(images)
            if count % accumulation:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(training_config.get("grad_clip", 1.0)))
                optimizer_start = optimizer_end = None
                if measured:
                    optimizer_start = torch.cuda.Event(enable_timing=True)
                    optimizer_end = torch.cuda.Event(enable_timing=True)
                    optimizer_start.record()
                scaler.step(optimizer)
                scaler.update()
                if measured:
                    optimizer_end.record()
                    compute_event_pairs.append((optimizer_start, optimizer_end))
                optimizer.zero_grad(set_to_none=True)
            return loader_wait, samples

        warmup_batches = accumulation
        run_training_batches(warmup_batches, measured=False)
        measured_batches = max(
            accumulation, (max_batches // accumulation) * accumulation)
        torch.cuda.synchronize(device)
        loader_wait = 0.0
        train_samples = 0
        window_seconds = []
        window_sample_counts = []
        for window in range(2):
            if not settings["persistent_workers"]:
                shutdown = getattr(train_iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
            if hasattr(train_sampler, "set_epoch"):
                train_sampler.set_epoch(window + 1)
            train_iterator = iter(train_loader)
            window_start = time.perf_counter()
            window_wait, window_samples = run_training_batches(
                measured_batches, measured=True)
            torch.cuda.synchronize(device)
            window_seconds.append(time.perf_counter() - window_start)
            loader_wait += window_wait
            train_samples += window_samples
            window_sample_counts.append(window_samples)
            utilization = _gpu_utilization()
            if utilization is not None:
                utilization_samples.append(utilization)
        train_seconds = sum(window_seconds)
        sustained_samples_per_second = [
            samples / max(seconds, 1e-9)
            for samples, seconds in zip(window_sample_counts, window_seconds)
        ]

        model.eval()
        validation_samples = 0
        validation_start = time.perf_counter()
        validation_iterator = iter(validation_loader)
        with torch.inference_mode():
            for _ in range(min(max_batches, len(validation_loader))):
                images, _ = next(validation_iterator)
                images = images.to(
                    device, non_blocking=settings["pin_memory"],
                    memory_format=(torch.channels_last
                                   if settings["channels_last"] else torch.contiguous_format))
                with torch.autocast(device_type="cuda", enabled=settings["amp"]):
                    model(images)
                validation_samples += len(images)
        torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - validation_start
        free_after, _ = torch.cuda.mem_get_info(device)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        state_bytes = sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        )
        safe_headroom = (
            peak_reserved <= total_memory * (1.0 - headroom_fraction)
            and free_after >= total_memory * headroom_fraction
        )
        gpu_compute_seconds = sum(
            start_event.elapsed_time(end_event) / 1000
            for start_event, end_event in compute_event_pairs)
        gpu_compute_per_batch = gpu_compute_seconds / max(measured_batches * 2, 1)
        data_wait_per_batch = loader_wait / max(measured_batches * 2, 1)
        mean_utilization = (
            sum(utilization_samples) / len(utilization_samples)
            if utilization_samples else None)
        verdict = classify_pipeline(
            data_wait_seconds_per_batch=data_wait_per_batch,
            gpu_compute_seconds_per_batch=gpu_compute_per_batch,
            mean_gpu_utilization_percent=mean_utilization)
        profile.update({
            "status": "passed" if safe_headroom else "unsafe_headroom",
            "safe_vram_headroom": safe_headroom,
            "headroom_target_fraction": headroom_fraction,
            "gpu_total_gib": total_memory / 1024 ** 3,
            "gpu_free_before_gib": free_before / 1024 ** 3,
            "gpu_free_after_gib": free_after / 1024 ** 3,
            "peak_allocated_gib": peak_allocated / 1024 ** 3,
            "peak_reserved_gib": peak_reserved / 1024 ** 3,
            "optimizer_state_bytes": int(state_bytes),
            "optimizer_state_gib": state_bytes / 1024 ** 3,
            "end_to_end_samples_per_second": (
                train_samples / max(train_seconds, 1e-9)),
            "sustained_window_samples_per_second": sustained_samples_per_second,
            "gpu_compute_seconds_per_batch": gpu_compute_per_batch,
            "training_samples_per_second": train_samples / max(train_seconds, 1e-9),
            "data_loading_seconds_per_batch": loader_wait / (measured_batches * 2),
            "training_seconds": train_seconds,
            "measured_batches": measured_batches * 2,
            "training_windows": 2,
            "optimizer_steps_measured": (measured_batches * 2) // accumulation,
            "validation_samples_per_second": (
                validation_samples / max(validation_seconds, 1e-9)),
            "validation_samples_measured": validation_samples,
            "gpu_utilization_percent": mean_utilization,
            "gpu_utilization_sample_count": len(utilization_samples),
            "pipeline_verdict": verdict["verdict"],
            "data_wait_fraction": verdict["data_wait_fraction"],
        })
    except torch.cuda.OutOfMemoryError as exc:
        profile.update({
            "status": "out_of_memory",
            "safe_vram_headroom": False,
            "error": str(exc).splitlines()[0],
        })
        try:
            profile["peak_allocated_gib"] = (
                torch.cuda.max_memory_allocated(device) / 1024 ** 3)
            profile["peak_reserved_gib"] = (
                torch.cuda.max_memory_reserved(device) / 1024 ** 3)
        except RuntimeError:
            pass
    finally:
        try:
            for iterator in (train_iterator, validation_iterator):
                shutdown = getattr(iterator, "_shutdown_workers", None)
                if shutdown is not None:
                    shutdown()
        finally:
            try:
                del (model, optimizer, criterion, scaler, train_loader,
                     validation_loader, images, targets, loss)
                torch.cuda.empty_cache()
            finally:
                torch.backends.cudnn.benchmark = old_cudnn_benchmark
                torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
                torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
    return profile


def run_gpu_optimization(*args: Any, **kwargs: Any) -> Path:
    from .telemetry import HardwareTelemetry

    root = Path(kwargs.get("output_root", PROJECT_ROOT))
    telemetry_path = (
        root / "outputs" / "optimization"
        / f"hardware_stats_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    telemetry = HardwareTelemetry(telemetry_path, interval_seconds=2.0)
    telemetry.start()
    try:
        report_path = _run_gpu_optimization(*args, **kwargs)
    finally:
        telemetry.stop()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["hardware_stats_path"] = str(telemetry_path)
    report["hardware_telemetry"] = telemetry.summary()
    for model in report.get("models", []):
        model["hardware_stats_path"] = str(telemetry_path)
        model["max_temperature_c"] = telemetry.summary()["max_temperature_c"]
        model["mean_sm_clock_mhz"] = telemetry.summary()["mean_sm_clock_mhz"]
        model["thermal_throttle_samples"] = (
            telemetry.summary()["thermal_throttle_samples"])
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def _run_gpu_optimization(
    model_ids: list[str],
    *,
    max_batch_size: int = 512,
    max_batches: int = 20,
    train_percent: float = 5.0,
    val_percent: float = 10.0,
    tile_shape: tuple[int, int] = (256, 256),
    worker_counts: list[int] | None = None,
    prefetch_factors: list[int] | None = None,
    headroom_fraction: float = 0.10,
    empty_fraction: float = 0.15,
    epochs: int = 40,
    output_root: str | Path = PROJECT_ROOT,
) -> Path:
    """Measure disposable model training steps and persist stable recommendations."""
    import pandas as pd
    import torch

    from src.experiment_console.config import resolve_experiment_config
    from src.experiment_console.empty_tiles import (
        EmptyTileEpochSampler,
        inspect_training_tiles,
        load_hard_negative_weights,
    )
    from src.experiment_console.selection import (
        select_split,
        tile_rows_for_selection,
    )
    from src.experiment_console.tile_cache import current_cache_path
    from src.multilabel_dataset import MultiLabelSteelTileDataset

    if max_batches < 1 or epochs < 1:
        raise ValueError("max_batches and epochs must be positive")
    if not 0 < headroom_fraction < 0.5:
        raise ValueError("headroom_fraction must be between 0 and 0.5")
    if not math.isfinite(empty_fraction) or not 0 <= empty_fraction <= 1:
        raise ValueError("empty_fraction must be between 0 and 1")
    worker_counts = sorted(set(worker_counts or [2, 4, 6]))
    prefetch_factors = sorted(set(prefetch_factors or [1, 2, 4]))
    if any(worker < 0 for worker in worker_counts):
        raise ValueError("DataLoader worker counts cannot be negative")
    if any(factor < 1 for factor in prefetch_factors):
        raise ValueError("Prefetch factors must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no optimization benchmark was run")
    sizes = build_batch_size_sweep(max_batch_size)
    device = torch.device("cuda")
    hardware = torch.cuda.get_device_properties(device)
    report_models = []
    run_profiles = []
    for model_id in model_ids:
        config = resolve_experiment_config(model_id, {
            "train_percent": train_percent,
            "val_percent": val_percent,
            "tile_shape": tile_shape,
            "empty_fraction": empty_fraction,
        })
        data_config = config["data"]
        training_config = config["training"]
        original_settings = _settings_from_config(config)
        optimization_base = dict(original_settings)
        optimization_base.update({
            "batch_size": original_settings["batch_size"],
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": False,
            "workers": 2,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "amp": True,
            "channels_last": True,
            "cudnn_benchmark": True,
        })
        optimization_base["effective_batch_size"] = optimization_base["batch_size"]
        optimization_base["effective_batch_changed"] = (
            optimization_base["effective_batch_size"]
            != original_settings["effective_batch_size"])
        optimization_base["physical_batch_changed"] = False
        train_selection = select_split(
            data_config.get("splits_csv", "data/processed/splits.csv"),
            "train", train_percent,
            int(training_config["seed"]), tuple(data_config["tile_shape"]),
            tuple(data_config["image_shape"]))
        validation_selection = select_split(
            data_config.get("splits_csv", "data/processed/splits.csv"),
            "val", val_percent,
            int(training_config["seed"]), tuple(data_config["tile_shape"]),
            tuple(data_config["image_shape"]))
        full_train_selection = select_split(
            data_config.get("splits_csv", "data/processed/splits.csv"),
            "train", 100,
            int(training_config["seed"]), tuple(data_config["tile_shape"]),
            tuple(data_config["image_shape"]))
        full_validation_selection = select_split(
            data_config.get("splits_csv", "data/processed/splits.csv"),
            "val", 100,
            int(training_config["seed"]), tuple(data_config["tile_shape"]),
            tuple(data_config["image_shape"]))
        train_rows = tile_rows_for_selection(
            data_config["tiles_csv"], train_selection, "train")
        validation_rows = tile_rows_for_selection(
            data_config["tiles_csv"], validation_selection, "val")
        full_train_rows = tile_rows_for_selection(
            data_config["tiles_csv"], full_train_selection, "train")
        full_validation_rows = tile_rows_for_selection(
            data_config["tiles_csv"], full_validation_selection, "val")
        image_dir = Path(data_config["img_dir"])
        mask_dir = Path(data_config["multilabel_mask_dir"])
        if not image_dir.is_absolute():
            image_dir = PROJECT_ROOT / image_dir
        if not mask_dir.is_absolute():
            mask_dir = PROJECT_ROOT / mask_dir
        cache_dir = current_cache_path(config)
        selected_tile_stats = inspect_training_tiles(
            train_rows, mask_dir, tuple(data_config["tile_shape"]),
            cache_dir=cache_dir)
        if not selected_tile_stats["pixel_conservation_passed"]:
            raise RuntimeError(
                f"{model_id} optimization data failed defect-pixel conservation")
        full_train_tile_stats = inspect_training_tiles(
            full_train_rows, mask_dir, tuple(data_config["tile_shape"]),
            cache_dir=cache_dir)
        full_train_effective_tiles = (
            full_train_tile_stats["defect_tile_count"]
            + math.ceil(
                full_train_tile_stats["empty_available"] * empty_fraction))
        hard_negative_weights = load_hard_negative_weights(
            training_config.get("hard_negative_weights"), train_rows)
        train_sampler = EmptyTileEpochSampler(
            selected_tile_stats["empty_flags"], empty_fraction,
            int(training_config["seed"]),
            hard_negative_weights=hard_negative_weights)
        train_dataset = MultiLabelSteelTileDataset(
            data_config["tiles_csv"], image_dir, mask_dir, split="train",
            tile_size=tuple(data_config["tile_shape"]),
            use_clahe=bool(data_config["use_clahe"]),
            augment=training_config["augmentation"] != "none",
            aug_strength=training_config["augmentation"],
            normalize_imagenet=data_config.get("normalize_imagenet", True),
            image_mean=data_config.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_config.get("image_std", (0.229, 0.224, 0.225)),
            rows=pd.DataFrame(train_rows), cache_dir=cache_dir)
        validation_dataset = MultiLabelSteelTileDataset(
            data_config["tiles_csv"], image_dir, mask_dir, split="val",
            tile_size=tuple(data_config["tile_shape"]),
            use_clahe=bool(data_config["use_clahe"]), augment=False,
            normalize_imagenet=data_config.get("normalize_imagenet", True),
            image_mean=data_config.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_config.get("image_std", (0.229, 0.224, 0.225)),
            rows=pd.DataFrame(validation_rows), cache_dir=cache_dir)
        profiles: list[dict[str, Any]] = []
        profiles_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}

        def measure(settings: dict[str, Any], phase: str) -> dict[str, Any]:
            settings = _normalize_settings(settings)
            key = _settings_key(settings)
            if key not in profiles_by_key:
                print(
                    f"{model_id} profile {len(profiles) + 1}: {phase}, "
                    f"batch={settings['batch_size']} x "
                    f"{settings['gradient_accumulation_steps']}, "
                    f"checkpoint={settings['gradient_checkpointing']}, "
                    f"workers={settings['workers']} ...",
                    flush=True)
                profile = _measure_profile(
                    model_id, config, train_dataset, validation_dataset,
                    train_sampler, settings, max_batches=max_batches,
                    headroom_fraction=headroom_fraction)
                profile["phase"] = phase
                profiles_by_key[key] = profile
                profiles.append(profile)
                throughput = profile.get("end_to_end_samples_per_second")
                memory = profile.get("peak_reserved_gib")
                print(
                    f"  {profile['status']}: "
                    f"{throughput:.2f} samples/s, "
                    f"{memory:.2f} GiB peak reserved"
                    if throughput is not None and memory is not None
                    else f"  {profile['status']}: no stable throughput measurement",
                    flush=True)
            return profiles_by_key[key]

        baseline = measure(original_settings, "original")
        target_effective = original_settings["effective_batch_size"]
        blocked_checkpointing: set[bool] = set()
        batch_profiles = []
        for batch_size in sizes:
            for checkpointing in (True, False):
                settings = make_profile_settings(
                    optimization_base, batch_size, target_effective,
                    gradient_checkpointing=checkpointing)
                if checkpointing in blocked_checkpointing:
                    profile = {
                        "model_id": model_id,
                        "settings": settings,
                        "batch_size": batch_size,
                        "gradient_checkpointing": checkpointing,
                        "status": "skipped_after_unsafe_profile",
                        "safe_vram_headroom": False,
                        "optimizer_updates_performed": False,
                    }
                    profiles.append(profile)
                    print(
                        f"{model_id} batch={batch_size} checkpoint="
                        f"{checkpointing}: skipped after unsafe/OOM profile",
                        flush=True)
                    continue
                profile = measure(settings, "batch_checkpoint_sweep")
                batch_profiles.append(profile)
                if not profile.get("safe_vram_headroom"):
                    blocked_checkpointing.add(checkpointing)
        try:
            working = dict(select_fastest_stable_profile(batch_profiles)["settings"])
        except ValueError:
            try:
                working = dict(select_fastest_stable_profile(profiles)["settings"])
            except ValueError:
                report_models.append(optimization_summary(
                    model_id, original_settings, None, profiles,
                    full_train_tiles=full_train_effective_tiles,
                    full_validation_tiles=len(full_validation_rows), epochs=epochs,
                    full_train_tiles_before_empty_sampling=len(full_train_rows),
                    empty_fraction=empty_fraction))
                run_profiles.extend(profiles)
                continue

        worker_profiles = []
        for workers in worker_counts:
            candidate = dict(working)
            candidate["workers"] = workers
            candidate["persistent_workers"] = (
                bool(working["persistent_workers"]) if workers else False)
            candidate["prefetch_factor"] = (
                int(working["prefetch_factor"]) if workers else 1)
            worker_profiles.append(measure(candidate, "worker_sweep"))
        try:
            working = dict(select_fastest_stable_profile(worker_profiles)["settings"])
        except ValueError:
            pass

        channels_last_profiles = []
        for channels_last in (False, True):
            candidate = dict(working)
            candidate["channels_last"] = channels_last
            channels_last_profiles.append(
                measure(candidate, "channels_last_sweep"))
        try:
            working = dict(
                select_fastest_stable_profile(channels_last_profiles)["settings"])
        except ValueError:
            pass

        cudnn_profiles = []
        for cudnn_benchmark in (False, True):
            candidate = dict(working)
            candidate["cudnn_benchmark"] = cudnn_benchmark
            cudnn_profiles.append(measure(candidate, "cudnn_benchmark_sweep"))
        try:
            working = dict(
                select_fastest_stable_profile(cudnn_profiles)["settings"])
        except ValueError:
            pass

        pin_profiles = []
        for pin_memory in (False, True):
            candidate = dict(working)
            candidate["pin_memory"] = pin_memory
            pin_profiles.append(measure(candidate, "pinned_memory_sweep"))
        try:
            working = dict(select_fastest_stable_profile(pin_profiles)["settings"])
        except ValueError:
            pass

        if working["workers"] > 0:
            persistent_profiles = []
            for persistent in (False, True):
                candidate = dict(working)
                candidate["persistent_workers"] = persistent
                persistent_profiles.append(
                    measure(candidate, "persistent_worker_sweep"))
            try:
                working = dict(
                    select_fastest_stable_profile(persistent_profiles)["settings"])
            except ValueError:
                pass

            prefetch_profiles = []
            for prefetch in prefetch_factors:
                candidate = dict(working)
                candidate["prefetch_factor"] = prefetch
                prefetch_profiles.append(measure(candidate, "prefetch_sweep"))
            try:
                working = dict(select_fastest_stable_profile(prefetch_profiles)["settings"])
            except ValueError:
                pass

        measure(working, "combined_confirmation")
        try:
            recommended = select_fastest_stable_profile(profiles)
        except ValueError:
            recommended = None
        summary = optimization_summary(
            model_id, original_settings, recommended, profiles,
            full_train_tiles=full_train_effective_tiles,
            full_validation_tiles=len(full_validation_rows), epochs=epochs,
            full_train_tiles_before_empty_sampling=len(full_train_rows),
            empty_fraction=empty_fraction)
        summary["optimization_profile_train_percent"] = train_percent
        summary["optimization_profile_validation_percent"] = val_percent
        summary["tile_shape"] = list(data_config["tile_shape"])
        summary["gpu_name"] = hardware.name
        summary["headroom_target_fraction"] = headroom_fraction
        summary["optimization_profile_train_image_ids_sha256"] = (
            train_selection["image_ids_sha256"])
        summary["optimization_profile_validation_image_ids_sha256"] = (
            validation_selection["image_ids_sha256"])
        summary["profile_count"] = len(profiles)
        if recommended:
            summary["recommendation_path"] = str(save_recommendation(
                model_id, recommended["settings"],
                {**recommended, "tile_shape": list(data_config["tile_shape"]),
                 "gpu_name": hardware.name,
                 "full_train_tiles": full_train_effective_tiles,
                 "full_train_tiles_before_empty_sampling": len(full_train_rows),
                 "empty_fraction": empty_fraction},
                original_settings=original_settings, root=output_root))
        report_models.append(summary)
        run_profiles.extend(profiles)

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu_name": hardware.name,
        "gpu_total_memory_gib": hardware.total_memory / 1024 ** 3,
        "max_batch_size": max_batch_size,
        "batch_sizes_considered": sizes,
        "max_batches_per_profile": max_batches,
        "headroom_target_fraction": headroom_fraction,
        "empty_fraction": empty_fraction,
        "optimizer_updates_performed": True,
        "optimizer_updates_were_on_temporary_models_only": True,
        "model_weights_saved": False,
        "test_split_used": False,
        "models": report_models,
        "profiles": run_profiles,
    }
    report_path = write_optimization_report(report, output_root)
    return report_path

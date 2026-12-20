"""Preliminary and measured runtime/memory estimates."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT
from src.experiment_console.optimization import recommendation_path

SMOKE_REPORT = PROJECT_ROOT / "outputs" / "multilabel" / "smoke_test_report.json"


def _smoke_results() -> dict[str, dict[str, Any]]:
    if not SMOKE_REPORT.is_file():
        return {}
    data = json.loads(SMOKE_REPORT.read_text(encoding="utf-8"))
    return {row["model_id"]: row for row in data.get("results", [])}


def estimate_experiment(config: dict[str, Any], train_selection: dict[str, Any],
                        val_selection: dict[str, Any],
                        available_vram_gib: float | None = None) -> dict[str, Any]:
    model_id = config["model"]["id"]
    train = config["training"]
    data = config["data"]
    results = _smoke_results()
    smoke = results.get(model_id)
    if smoke is None:
        raise ValueError(f"No prior smoke-test estimate exists for {model_id}")
    height, width = data["tile_shape"]
    batch_size = int(train["batch_size"])
    baseline_batch = int(smoke["batch_size"])
    area_scale = (height * width) / (256 * 256)
    batch_scale = batch_size / baseline_batch
    train_tiles = int(train_selection["selected_tiles"])
    effective_train_tiles = train_tiles
    empty_sampling_estimate_source = "conservative all-selected-tiles estimate"
    val_tiles = int(val_selection["selected_tiles"])
    train_step = float(smoke["train_step_seconds_median"]) * batch_scale * area_scale
    val_step = float(smoke["validation_step_seconds_median"]) * batch_scale * area_scale
    train_batches = math.ceil(effective_train_tiles / batch_size)
    val_batches = math.ceil(val_tiles / batch_size)

    matching_benchmark = None
    expected_variant = {
        "workers": int(data.get("num_workers", 0)),
        "gradient_checkpointing": bool(
            config["model"].get("gradient_checkpointing", True)),
        "amp": bool(train.get("amp", True)),
        "channels_last": bool(train.get("channels_last", True)),
        "pin_memory": bool(train.get("pin_memory", True)),
        "persistent_workers": bool(
            train.get("persistent_workers", int(data.get("num_workers", 0)) > 0)),
    }
    benchmark_dir = PROJECT_ROOT / "outputs" / "benchmarks"
    if benchmark_dir.is_dir():
        for path in sorted(benchmark_dir.glob("*.json"), reverse=True):
            report = json.loads(path.read_text(encoding="utf-8"))
            for item in report.get("results", []):
                if (item.get("model_id") == model_id
                        and item.get("batch_size") == batch_size
                        and item.get("tile_shape") == [height, width]
                        and all(item.get(key) == value
                                for key, value in expected_variant.items())
                        and item.get("status") == "passed"):
                    matching_benchmark = item
                    break
            if matching_benchmark:
                break
    matching_optimization = None
    optimized_path = recommendation_path(model_id)
    if optimized_path.is_file():
        recommendation = yaml.safe_load(
            optimized_path.read_text(encoding="utf-8")) or {}
        optimized_settings = recommendation.get("settings", {})
        optimized_metrics = recommendation.get("metrics", {})
        expected_optimized_settings = {
            "batch_size": batch_size,
            "gradient_accumulation_steps": int(
                train["gradient_accumulation_steps"]),
            "gradient_checkpointing": bool(
                config["model"].get("gradient_checkpointing", True)),
            "workers": int(data.get("num_workers", 0)),
            "pin_memory": bool(train.get("pin_memory", True)),
            "persistent_workers": bool(train.get(
                "persistent_workers", int(data.get("num_workers", 0)) > 0)),
            "prefetch_factor": int(train.get("prefetch_factor", 2))
                if int(data.get("num_workers", 0)) > 0 else 1,
            "amp": bool(train.get("amp", True)),
            "channels_last": bool(train.get("channels_last", True)),
            "cudnn_benchmark": bool(train.get("cudnn_benchmark", False)),
            "optimizer": str(train["optimizer"]),
        }
        if (recommendation.get("model_id") == model_id
                and all(optimized_settings.get(key) == value
                        for key, value in expected_optimized_settings.items())
                and optimized_metrics.get("tile_shape") == [height, width]
                and float(optimized_metrics.get(
                    "empty_fraction", train.get("empty_fraction", 0.15)))
                == float(train.get("empty_fraction", 0.15))
                and optimized_metrics.get("end_to_end_samples_per_second")
                and optimized_metrics.get("validation_samples_per_second")):
            matching_optimization = optimized_metrics

    if matching_optimization:
        measured_full_train_tiles = matching_optimization.get("full_train_tiles")
        measured_full_train_tiles_before_sampling = (
            matching_optimization.get("full_train_tiles_before_empty_sampling"))
        if (measured_full_train_tiles is not None
                and measured_full_train_tiles_before_sampling):
            effective_train_tiles = math.ceil(
                train_tiles * float(measured_full_train_tiles)
                / float(measured_full_train_tiles_before_sampling))
            empty_sampling_estimate_source = (
                "scaled from measured full-training empty-tile counts")
        throughput = float(
            matching_optimization["end_to_end_samples_per_second"])
        val_throughput = float(
            matching_optimization["validation_samples_per_second"])
        epoch_seconds = effective_train_tiles / throughput + val_tiles / val_throughput
        measured_vram = float(matching_optimization["peak_reserved_gib"])
        confidence = (
            "measured optimizer-aware throughput match with two sustained windows")
        estimate_source = "user-run GPU optimizer profile"
    elif matching_benchmark:
        throughput = float(matching_benchmark["train_samples_per_second"])
        val_throughput = float(matching_benchmark["validation_samples_per_second"])
        epoch_seconds = effective_train_tiles / throughput + val_tiles / val_throughput
        measured_vram = float(matching_benchmark["peak_reserved_gib"])
        confidence = "measured benchmark match; duration includes measured tile throughput"
        estimate_source = "user-run benchmark"
    else:
        epoch_seconds = train_batches * train_step + val_batches * val_step
        base_peak = float(smoke["peak_allocated_gib"])
        static_memory = min(base_peak * 0.5, 0.25)
        activation_memory = max(base_peak - static_memory, 0.05)
        checkpoint_factor = 1.0 if config["model"]["gradient_checkpointing"] else 1.35
        measured_vram = static_memory + activation_memory * batch_scale * area_scale * checkpoint_factor
        confidence = "preliminary scaling estimate from prior smoke steps; benchmark this exact setup"
        estimate_source = "previous GPU smoke profile"

    epoch_seconds *= 1.3
    epochs = int(train["epochs"])
    planned_seconds = epoch_seconds * epochs
    early_stop = bool(train.get("early_stopping", True))
    earliest_epochs = min(epochs, int(train.get("early_stopping_patience", 8)) + 1) \
        if early_stop else epochs
    return {
        "model_id": model_id,
        "epochs": epochs,
        "train_percent": float(data["train_percent"]),
        "val_percent": float(data["val_percent"]),
        "train_tiles": train_tiles,
        "effective_training_tiles_per_epoch": effective_train_tiles,
        "empty_sampling_verified_from_masks": False,
        "empty_sampling_estimate_source": empty_sampling_estimate_source,
        "empty_fraction": float(train.get("empty_fraction", 0.15)),
        "validation_tiles": val_tiles,
        "batch_size": batch_size,
        "gradient_accumulation_steps": int(train["gradient_accumulation_steps"]),
        "tile_shape": [height, width],
        "estimated_seconds_per_epoch": epoch_seconds,
        "estimated_total_seconds": planned_seconds,
        "estimated_earliest_stop_seconds": epoch_seconds * earliest_epochs,
        "estimated_vram_allocated_gib": measured_vram,
        "available_vram_gib": available_vram_gib,
        "confidence": confidence,
        "source": estimate_source,
        "expected_completion": (
            datetime.now().astimezone() + timedelta(seconds=planned_seconds)
        ).isoformat(timespec="minutes"),
    }


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f"{hours}h {minutes:02d}m"

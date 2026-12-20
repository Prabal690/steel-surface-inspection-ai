"""Terminal experiment manager. Opening it never starts training."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT, resolve_path
from src.experiment_console.benchmark import (
    build_variant_matrix,
    _gpu_utilization,
    run_gpu_benchmark,
)
from src.experiment_console.config import (
    MODEL_CONFIGS,
    MODEL_REGISTRY,
    OPTIMIZERS,
    LOSSES,
    config_yaml,
    parse_tile_shape,
    resolve_experiment_config,
)
from src.experiment_console.estimates import (
    estimate_experiment,
    format_duration,
)
from src.experiment_console.optimization import (
    build_batch_size_sweep,
    load_recommended_settings,
    run_gpu_optimization,
)
from src.experiment_console.profiling import run_pipeline_profile
from src.experiment_console.tile_cache import plan_tile_cache, build_tile_cache
from src.experiment_console.reports import (
    compare_experiments,
    discover_experiments,
    find_experiment,
    probability_storage_estimate,
    write_comparison_report,
)
from src.experiment_console.runner import (
    materialize_plan,
    new_experiment_id,
    plan_experiment,
    run_queue,
)
from src.experiment_console.selection import (
    read_split_records,
    select_split,
    tile_rows_for_selection,
)
from src.experiment_console.state import (
    ExperimentLock,
    QueueStore,
    process_is_alive,
    write_control_file,
)


def _raw_image_count() -> int | None:
    directory = PROJECT_ROOT / "data" / "raw" / "images"
    if not directory.is_dir():
        return None
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sum(1 for path in directory.iterdir()
               if path.is_file() and path.suffix.lower() in valid)


def _ram_info() -> tuple[float | None, float | None]:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Windows could not report system memory")
        return (status.ullTotalPhys / (1024 ** 3),
                status.ullAvailPhys / (1024 ** 3))
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page_size / (1024 ** 3)
        available = os.sysconf("SC_AVPHYS_PAGES") * page_size / (1024 ** 3)
        return total, available
    except (AttributeError, OSError, ValueError):
        return None, None


def _gpu_info() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"available": False, "name": "Unavailable", "total_gib": 0.0,
                "free_gib": 0.0, "utilization": None}
    properties = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {
        "available": True,
        "name": properties.name,
        "total_gib": total / (1024 ** 3),
        "free_gib": free / (1024 ** 3),
        "utilization": _gpu_utilization(),
    }


def show_system_info() -> None:
    info = _gpu_info()
    total_ram, free_ram = _ram_info()
    ram_display = (f"{total_ram:.1f} GiB total, {free_ram:.1f} GiB available"
                   if total_ram is not None and free_ram is not None else "unavailable")
    print("\nSYSTEM INFORMATION")
    print("-" * 58)
    print(f"GPU                  : {info['name']}")
    print(f"VRAM                 : {info['total_gib']:.1f} GiB total, "
          f"{info['free_gib']:.1f} GiB currently free")
    print(f"GPU utilization      : "
          f"{str(info['utilization']) + '%' if info['utilization'] is not None else 'unavailable'}")
    print(f"CUDA                 : {'Available' if info['available'] else 'Unavailable'}")
    print(f"Dataset              : {_raw_image_count() or 'not found'} raw images")
    print(f"Registered models    : {len(MODEL_REGISTRY)}")
    print(f"Python               : {sys.version.split()[0]}")
    print(f"CPU                  : {platform.processor() or 'Unknown'} "
          f"({os.cpu_count() or 'unknown'} logical cores)")
    print(f"RAM                  : {ram_display}")
    print(f"Operating system     : {platform.platform()}")


def show_models() -> None:
    print("\nREGISTERED FOUR-CHANNEL MODELS")
    print("-" * 58)
    for model_id in sorted(MODEL_REGISTRY):
        spec = MODEL_REGISTRY[model_id]
        print(f"{model_id}  {spec['name']} / {spec['encoder']} "
              f"({spec['implementation']})")
    print("The historical five-class trainer remains available as train.py.")


def show_dataset_statistics() -> None:
    split_path = PROJECT_ROOT / "data" / "processed" / "splits.csv"
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Prepared split file not found: {split_path}; run the documented "
            "data-preparation command manually before using this console.")
    stats_path = PROJECT_ROOT / "data" / "processed" / "multilabel_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    print("\nDATASET STATISTICS (image-level existing splits; no split is modified)")
    print("-" * 58)
    for split in ("train", "val", "test"):
        records = read_split_records(split_path, split)
        class_counts = {class_id: 0 for class_id in range(1, 5)}
        normal = 0
        for row in records:
            signature = row["signature"].strip().lower()
            if not signature or signature == "normal":
                normal += 1
            else:
                for value in signature.split("+"):
                    class_id = int(value)
                    if class_id in class_counts:
                        class_counts[class_id] += 1
        print(f"{split:5s}: {len(records):5d} images | normal {normal:5d} | "
              f"defective {len(records) - normal:5d} | "
              + " ".join(f"class_{key}={value}" for key, value in class_counts.items()))
        split_stats = stats.get(split, {})
        if split_stats:
            print("       positive pixels: " + ", ".join(
                f"class_{key}={value}" for key, value in
                split_stats.get("class_pixels", {}).items()))
    print("Test split is reserved for final evaluation and is never selected by training.")


def _experiment_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides = {
        "epochs": getattr(args, "epochs", None),
        "train_percent": getattr(args, "train_percent", None),
        "val_percent": getattr(args, "val_percent", None),
        "batch_size": getattr(args, "batch_size", None),
        "gradient_accumulation_steps": getattr(args, "gradient_accumulation_steps", None),
        "lr": getattr(args, "lr", None),
        "optimizer": getattr(args, "optimizer", None),
        "loss": getattr(args, "loss", None),
        "workers": getattr(args, "workers", None),
        "tile_shape": getattr(args, "tile_shape", None),
        "tile_height": getattr(args, "tile_height", None),
        "tile_width": getattr(args, "tile_width", None),
        "amp": getattr(args, "amp", None),
        "gradient_checkpointing": getattr(args, "gradient_checkpointing", None),
        "freeze_encoder_epochs": getattr(args, "freeze_encoder_epochs", None),
        "early_stopping": getattr(args, "early_stopping", None),
        "patience": getattr(args, "patience", None),
        "augmentation": getattr(args, "augmentation", None),
        "rare_sampling": getattr(args, "rare_sampling", None),
        "clahe": getattr(args, "clahe", None),
        "channels_last": getattr(args, "channels_last", None),
        "pin_memory": getattr(args, "pin_memory", None),
        "persistent_workers": getattr(args, "persistent_workers", None),
        "prefetch_factor": getattr(args, "prefetch_factor", None),
        "empty_fraction": getattr(args, "empty_fraction", None),
        "val_every": getattr(args, "val_every", None),
        "train_val_percent": getattr(args, "train_val_percent", None),
        "hard_negative_weights": getattr(args, "hard_negative_weights", None),
        "weight_decay": getattr(args, "weight_decay", None),
        "momentum": getattr(args, "momentum", None),
        "cudnn_benchmark": getattr(args, "cudnn_benchmark", None),
        "seed": getattr(args, "seed", None),
        "name": getattr(args, "name", None),
        "pilot": getattr(args, "pilot", False),
        "allow_weight_download": getattr(args, "allow_weight_download", False),
    }
    if overrides["pilot"]:
        overrides["epochs"] = overrides["epochs"] or 2
        overrides["train_percent"] = overrides["train_percent"] or 5
        overrides["val_percent"] = overrides["val_percent"] or 10
    return {key: value for key, value in overrides.items()
            if value is not None or key in {"pilot", "allow_weight_download"}}


def _available_vram() -> float | None:
    return _gpu_info()["free_gib"] or None


def _prepare_plans(args: argparse.Namespace, models: list[str]) -> list[dict[str, Any]]:
    overrides = _experiment_overrides(args)
    plans = []
    for model_id in models:
        model_overrides = overrides
        recommendation = None
        recommendation_warning = None
        if getattr(args, "optimized", False):
            try:
                settings, recommendation = load_recommended_settings(model_id)
            except FileNotFoundError as exc:
                if not getattr(args, "dry_run", False):
                    raise
                recommendation_warning = str(exc)
            else:
                recommended = {
                    "batch_size": settings["batch_size"],
                    "gradient_accumulation_steps": settings[
                        "gradient_accumulation_steps"],
                    "gradient_checkpointing": settings["gradient_checkpointing"],
                    "workers": settings["workers"],
                    "pin_memory": settings["pin_memory"],
                    "persistent_workers": settings["persistent_workers"],
                    "prefetch_factor": settings["prefetch_factor"],
                    "amp": settings["amp"],
                    "channels_last": settings["channels_last"],
                    "cudnn_benchmark": settings["cudnn_benchmark"],
                }
                model_overrides = {**recommended, **overrides}
        plan = plan_experiment(
            model_id, model_overrides, config_path=getattr(args, "config", None))
        if getattr(args, "optimized", False):
            if recommendation is not None:
                plan["optimized_recommendation"] = recommendation
            if recommendation_warning:
                plan["optimized_recommendation_warning"] = recommendation_warning
        estimate = estimate_experiment(
            plan["config"], plan["train_selection"], plan["validation_selection"],
            available_vram_gib=_available_vram())
        plan["estimate"] = estimate
        plans.append(plan)
    return plans


def _display_plans(plans: list[dict[str, Any]]) -> None:
    for plan in plans:
        from src.experiment_console.runner import display_plan
        display_plan(plan)
        recommendation = plan.get("optimized_recommendation")
        if recommendation:
            metrics = recommendation.get("metrics", {})
            print("Measured per-model GPU optimization settings are applied; "
                  "explicit command-line values take precedence.")
            print(f"  Profile throughput: "
                  f"{metrics.get('end_to_end_samples_per_second', 'unknown')} samples/s")
            print(f"  Peak reserved VRAM: "
                  f"{metrics.get('peak_reserved_gib', 'unknown')} GiB")
            changes = recommendation.get("optimization_behavior_changes", {})
            if changes.get("physical_batch_changed") or changes.get(
                    "effective_batch_changed"):
                print("  WARNING: The measured physical/effective batch differs "
                      "from the original and may change optimization behavior.")
        if plan.get("optimized_recommendation_warning"):
            print("OPTIMIZED DRY-RUN NOTE: " +
                  plan["optimized_recommendation_warning"])
            print("Resolved using registered settings; run optimize first to "
                  "resolve a measured recommendation.")
        print("FULL RESOLVED CONFIGURATION")
        print(config_yaml(plan["config"]))


def _jobs_from_plans(plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs = []
    for plan in plans:
        jobs.append({
            "experiment_id": plan["experiment_id"],
            "model_id": plan["model_id"],
            "output_dir": plan["output_dir"],
            "config_path": plan["config_path"],
            "selection_manifest": plan["selection_manifest"],
            "control_file": plan["control_file"],
            "config": plan["config"],
            "estimate": plan["estimate"],
            "parent_experiment": plan.get("parent_experiment"),
            "allow_weight_download": plan.get("allow_weight_download", False),
            "checkpoint": plan.get("checkpoint"),
            "resume_mode": plan.get("resume_mode"),
            "additional_epochs": plan.get("additional_epochs"),
            "scheduler_policy": plan.get("scheduler_policy"),
        })
    return jobs


def _execute_plans(plans: list[dict[str, Any]], queue_name: str,
                   queue_config: str | None = None) -> int:
    for plan in plans:
        materialize_plan(plan)
    store = QueueStore()
    queue_id = store.create_queue(
        queue_name, _jobs_from_plans(plans), config_path=queue_config)
    print(f"Starting explicitly requested queue {queue_id!r} with "
          f"{len(plans)} sequential job(s).")
    return run_queue(queue_id, store)


def _selected_models(args: argparse.Namespace) -> list[str]:
    choices = [key.upper() for key in (args.models or [])]
    if args.model:
        choices.append(args.model.upper())
    if args.all:
        if choices:
            raise ValueError("Use only one of --model, --models, or --all")
        choices = sorted(MODEL_REGISTRY)
    if not choices:
        raise ValueError("Select one model with --model, --models, or --all")
    if len(set(choices)) != len(choices):
        raise ValueError("A model may appear only once in the same queue")
    unknown = sorted(set(choices) - set(MODEL_REGISTRY))
    if unknown:
        raise ValueError(f"Unknown model ID(s) {unknown}; choose from {sorted(MODEL_REGISTRY)}")
    return choices


def _load_queue_config(path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Queue configuration not found: {config_path}")
    document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict) or not isinstance(document.get("experiments"), list):
        raise ValueError("Queue YAML must contain an experiments list")
    defaults = document.get("defaults", {})
    if not isinstance(defaults, dict):
        raise ValueError("Queue defaults must be a mapping")
    if not document["experiments"]:
        raise ValueError("Queue config must contain at least one experiment")
    queue_name = str(document.get("queue_name") or config_path.stem)
    specs = []
    for index, value in enumerate(document["experiments"], 1):
        if not isinstance(value, dict):
            raise ValueError(f"Queue experiment {index} must be a mapping")
        spec = {**defaults, **value}
        model_id = str(spec.pop("model", "")).upper()
        if model_id not in MODEL_REGISTRY:
            raise ValueError(
                f"Queue experiment {index} has unknown model {model_id!r}")
        specs.append({"model_id": model_id, "overrides": spec})
    return queue_name, specs


def _plan_queue(path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    queue_name, specs = _load_queue_config(path)
    plans = []
    for spec in specs:
        overrides = spec["overrides"]
        model_id = spec["model_id"]
        config_path = overrides.pop("config", None)
        plan = plan_experiment(model_id, overrides, config_path=config_path)
        plan["estimate"] = estimate_experiment(
            plan["config"], plan["train_selection"], plan["validation_selection"],
            available_vram_gib=_available_vram())
        plans.append(plan)
    return queue_name, plans


def _add_common_experiment_options(parser: argparse.ArgumentParser,
                                   include_model: bool = True) -> None:
    if include_model:
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--model", type=str.upper, choices=sorted(MODEL_REGISTRY))
        group.add_argument("--models", nargs="+", type=str.upper,
                           choices=sorted(MODEL_REGISTRY))
        group.add_argument("--all", action="store_true")
    parser.add_argument("--config", help="Existing model YAML recipe to start from")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-percent", type=float)
    parser.add_argument("--val-percent", type=float, default=None)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accumulation-steps", type=int,
                        dest="gradient_accumulation_steps")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--optimizer", choices=OPTIMIZERS)
    parser.add_argument("--loss", choices=LOSSES)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--tile-shape", help="Tile size N or rectangular HEIGHTxWIDTH")
    parser.add_argument("--tile-height", type=int)
    parser.add_argument("--tile-width", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gradient-checkpointing",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--freeze-encoder-epochs", type=int)
    parser.add_argument("--early-stopping",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--augmentation", choices=("none", "weak", "medium", "strong"))
    parser.add_argument("--rare-sampling",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--channels-last",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--persistent-workers",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--empty-fraction", type=float, default=None,
                        help="Fresh per-epoch fraction of ground-truth empty train tiles")
    parser.add_argument("--val-every", type=int,
                        help="Run training validation every N epochs")
    parser.add_argument("--train-val-percent", type=float,
                        help="Validation tile subset percentage during training")
    parser.add_argument("--hard-negative-weights",
                        help="JSON tile-weight map for sampling empty hard negatives")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--momentum", type=float)
    parser.add_argument("--cudnn-benchmark",
                        action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name", help="Human-readable experiment name")
    parser.add_argument("--pilot", action="store_true",
                        help="Default unspecified settings to 2 epochs, 5%% train, 10%% val")
    parser.add_argument("--allow-weight-download", action="store_true",
                        help="Explicitly permit model libraries to fetch missing encoder weights")


def _command_train(args: argparse.Namespace) -> int:
    models = _selected_models(args)
    plans = _prepare_plans(args, models)
    _display_plans(plans)
    if args.dry_run:
        print("DRY RUN: no experiment files, checkpoints, training, or GPU work were started.")
        return 0
    return _execute_plans(plans, args.queue_name or "manual_train")


def _command_queue(args: argparse.Namespace) -> int:
    if args.status:
        _show_queue_status()
        return 0
    if not args.config:
        raise ValueError("queue requires --config, or use --status")
    queue_name, plans = _plan_queue(args.config)
    _display_plans(plans)
    if args.dry_run:
        print("DRY RUN: queue was resolved but not saved or executed.")
        return 0
    return _execute_plans(plans, queue_name, str(args.config))


def _command_estimate(args: argparse.Namespace) -> int:
    plans = _prepare_plans(args, _selected_models(args))
    _display_plans(plans)
    if args.probability_storage_images:
        storage = probability_storage_estimate(args.probability_storage_images)
        print(f"Probability-map storage estimate: "
              f"{storage['gib_uncompressed']:.3f} GiB uncompressed "
              f"(four float16 channels per 256x1600 image).")
    return 0


def _read_experiment_config(record: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    directory = Path(record["_directory"])
    config_path = directory / "resolved_config.yaml"
    if not config_path.is_file():
        config_path = directory / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Resolved configuration not found under {directory}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid experiment configuration: {config_path}")
    return config, config_path


def _resume_job(experiment_id: str, dry_run: bool = False
                ) -> tuple[dict[str, Any], bool]:
    record = find_experiment(experiment_id)
    directory = Path(record["_directory"])
    config, config_path = _read_experiment_config(record)
    checkpoint = directory / "last.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"No resumable last.pth checkpoint exists for {experiment_id}: {checkpoint}")
    control_file = directory / "control.json"
    store = QueueStore()
    try:
        queue, old_job = store.find_job(experiment_id)
    except KeyError:
        old_job = {}
    if old_job.get("pid") and old_job.get("status") in {"RUNNING", "PAUSED"}:
        if process_is_alive(int(old_job["pid"])):
            if dry_run:
                print(f"Experiment {experiment_id} is live; a real resume would "
                      "release its pause control.")
                return {}, True
            write_control_file(control_file, "run")
            store.update_job(experiment_id, status="RUNNING")
            print(f"Resumed the paused live process for {experiment_id}.")
            return {}, True
    manifest_path = Path(record.get(
        "selection_manifest", directory / "dataset_selection.json"))
    if not manifest_path.is_absolute():
        manifest_path = directory / manifest_path
    job = {
        "experiment_id": experiment_id,
        "model_id": record["model_id"],
        "output_dir": str(directory),
        "config_path": str(config_path),
        "selection_manifest": str(manifest_path),
        "control_file": str(control_file),
        "config": config,
        "estimate": None,
        "parent_experiment": record.get("parent_experiment"),
        "allow_weight_download": False,
        "checkpoint": str(checkpoint),
        "resume_mode": "resume",
    }
    return job, False


def _command_resume(args: argparse.Namespace) -> int:
    job, already_running = _resume_job(args.experiment, dry_run=args.dry_run)
    if already_running:
        return 0
    print(f"Resume checkpoint: {job['checkpoint']}")
    if args.dry_run:
        print("DRY RUN: the saved model/optimizer/scheduler/scaler/RNG state would be restored.")
        return 0
    store = QueueStore()
    queue_id = store.create_queue(
        f"resume_{args.experiment}", [job])
    return run_queue(queue_id, store)


def _continuation_plan(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    parent = find_experiment(args.experiment if mode == "extend" else args.parent)
    parent_id = parent["experiment_id"]
    directory = Path(parent["_directory"])
    config, config_path = _read_experiment_config(parent)
    model_id = parent["model_id"]
    checkpoint = directory / ("last.pth" if mode == "extend" else "best.pth")
    if not checkpoint.is_file() and mode == "finetune":
        checkpoint = directory / "last.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    overrides = _experiment_overrides(args)
    overrides.pop("pilot", None)
    overrides.pop("allow_weight_download", None)
    plan = plan_experiment(
        model_id, overrides, config_path=config_path,
        parent_experiment=parent_id)
    plan["checkpoint"] = str(checkpoint)
    plan["resume_mode"] = mode
    plan["allow_weight_download"] = False
    if mode == "extend":
        if args.additional_epochs < 1:
            raise ValueError("--additional-epochs must be positive")
        plan["additional_epochs"] = args.additional_epochs
        plan["scheduler_policy"] = args.scheduler_policy
    plan["estimate"] = estimate_experiment(
        plan["config"], plan["train_selection"], plan["validation_selection"],
        available_vram_gib=_available_vram())
    return plan


def _command_extend(args: argparse.Namespace) -> int:
    plan = _continuation_plan(args, "extend")
    _display_plans([plan])
    if args.dry_run:
        print("DRY RUN: parent artifacts remain unchanged.")
        return 0
    return _execute_plans([plan], f"extend_{args.experiment}")


def _command_finetune(args: argparse.Namespace) -> int:
    plan = _continuation_plan(args, "finetune")
    _display_plans([plan])
    if args.dry_run:
        print("DRY RUN: a linked child experiment would start from model weights only.")
        return 0
    return _execute_plans([plan], f"finetune_{args.parent}")


def _command_pause(args: argparse.Namespace) -> int:
    record = find_experiment(args.experiment)
    directory = Path(record["_directory"])
    write_control_file(directory / "control.json", "pause")
    store = QueueStore()
    try:
        store.update_job(args.experiment, status="PAUSED",
                         pause_requested_at=time.time())
    except KeyError:
        pass
    print("Pause requested. The trainer pauses at the next epoch checkpoint boundary.")
    return 0


def _command_cancel(args: argparse.Namespace) -> int:
    record = find_experiment(args.experiment)
    directory = Path(record["_directory"])
    write_control_file(directory / "control.json", "cancel")
    print("Cancellation requested. The trainer will save at the next epoch boundary.")
    return 0


def _command_watch(args: argparse.Namespace) -> int:
    record = find_experiment(args.experiment)
    status_path = Path(record["_directory"]) / "training_status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"No live status file for {args.experiment}")
    model_id = record.get("model_id", "unknown")
    model_name = MODEL_REGISTRY.get(model_id, {}).get("name", model_id)
    train_percent = record.get("config", {}).get("data", {}).get(
        "train_percent", "unknown")
    while True:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        batch = int(status.get("batch", 0))
        batches = int(status.get("batches", 0))
        fraction = batch / batches if batches else 0.0
        bar = "#" * int(fraction * 20) + "-" * (20 - int(fraction * 20))
        phase = status.get("phase", "")
        latest_loss = status.get("loss")
        train_loss = (latest_loss if phase == "training" and latest_loss is not None
                      else status.get("train_loss"))
        validation_loss = (
            latest_loss if phase == "tile_validation" and latest_loss is not None
            else status.get("validation_loss"))
        per_class = status.get("validation_per_class", {})
        class_scores = " | ".join(
            f"{name}: {metrics['pooled_dice']:.3f}"
            if isinstance(metrics.get("pooled_dice"), (int, float))
            else f"{name}: pending"
            for name, metrics in per_class.items())
        remaining = status.get("estimated_remaining_seconds")
        remaining_display = format_duration(remaining) if remaining is not None else "unknown"
        allocated = status.get("peak_allocated_gib")
        allocated_display = f"{allocated:.2f} GiB" if allocated is not None else "unavailable"
        utilization = status.get("gpu_utilization_percent")
        utilization_display = (
            f"{utilization}%" if utilization is not None else "unavailable")
        elapsed = format_duration(status.get("elapsed_seconds", 0))
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")
            print("=" * 58)
            print("LIVE TRAINING MONITOR")
            print("=" * 58)
            print(f"Experiment           : {status.get('experiment_id')}")
            print(f"Model                : {model_id} {model_name}")
            print(f"Training dataset     : {train_percent}%")
            print(f"Queue position       : {status.get('queue_position', 1)}/"
                  f"{status.get('queue_total', 1)}")
            print(f"Epoch                : {status.get('epoch', 0)}/"
                  f"{status.get('epochs', 0)}")
            print(f"Phase / batch        : {phase or status.get('state')} "
                  f"{batch}/{batches} [{bar}]")
            print(f"Training loss        : "
                  f"{train_loss if train_loss is not None else 'pending'}")
            print(f"Tile validation loss : "
                  f"{validation_loss if validation_loss is not None else 'pending'}")
            print(f"Mean defect Dice     : "
                  f"{status.get('tile_validation_mean_defect_dice', 'pending')} "
                  "(tile-level validation)")
            print(f"Learning rate        : "
                  f"{status.get('lr', status.get('learning_rate', 'pending'))}")
            print(f"Per-class Dice       : {class_scores or 'pending'}")
            print(f"GPU utilization      : {utilization_display}")
            print(f"Allocated VRAM       : {allocated_display}")
            print(f"Samples/second       : "
                  f"{status.get('samples_per_second', 'pending')}")
            print(f"Elapsed / remaining  : {elapsed} / {remaining_display}")
            print(f"Expected completion  : "
                  f"{status.get('expected_completion', 'pending')}")
            print(f"Best checkpoint      : "
                  f"{status.get('best_checkpoint', 'pending')}")
            print("=" * 58)
        else:
            print(
                f"{status.get('experiment_id')} | {status.get('state')} | "
                f"epoch {status.get('epoch', 0)}/{status.get('epochs', 0)} | "
                f"{phase} batch {batch}/{batches} [{bar}] | "
                f"train_loss={train_loss} val_loss={validation_loss} | "
                f"remaining={remaining_display} VRAM={allocated_display}",
                flush=True)
        if status.get("state") in {
                "COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}:
            break
        time.sleep(max(1, args.interval))
    return 0


def _command_evaluate(args: argparse.Namespace) -> int:
    record = find_experiment(args.experiment)
    directory = Path(record["_directory"])
    checkpoint = Path(args.checkpoint) if args.checkpoint else directory / "best.pth"
    if not checkpoint.is_absolute():
        checkpoint = resolve_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    evaluation_id = (
        f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}")
    evaluation_dir = directory / "evaluations" / evaluation_id
    output = evaluation_dir / "full_image_validation.json"
    command = [
        sys.executable, str(PROJECT_ROOT / "evaluate_multilabel.py"),
        "--checkpoint", str(checkpoint), "--split", "val",
        "--output", str(output), "--batch-size", str(args.batch_size),
    ]
    if args.max_images:
        command.extend(["--max-images", str(args.max_images)])
    if args.save_probabilities:
        command.extend([
            "--save-probabilities", "--probability-dir",
            str(evaluation_dir / "probabilities"),
        ])
        config, _ = _read_experiment_config(record)
        height, width = config.get("data", {}).get("image_shape", [256, 1600])
        validation_available = len(read_split_records(
            config.get("data", {}).get(
                "splits_csv", "data/processed/splits.csv"), "val"))
        selected_count = max(1, math.ceil(
            validation_available
            * float(config.get("data", {}).get("val_percent", 100)) / 100))
        selection_path = Path(record.get("selection_manifest", ""))
        if not selection_path.is_absolute():
            selection_path = directory / selection_path
        if selection_path.is_file():
            selected_count = len(json.loads(
                selection_path.read_text(encoding="utf-8"))["validation"]["image_ids"])
        if args.max_images:
            selected_count = min(selected_count, args.max_images)
        storage = probability_storage_estimate(
            max(selected_count, 1), (int(height), int(width)))
        print(f"Probability-map estimate: {storage['gib_uncompressed']:.3f} GiB "
              "uncompressed float16 before inference.")
    if args.dry_run:
        print("VALIDATION-ONLY EVALUATION COMMAND")
        print(subprocess.list2cmdline(command))
        print("DRY RUN: inference was not executed; test split is not available here.")
        return 0
    with ExperimentLock():
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    record_path = directory / "experiment.json"
    clean_record = {key: value for key, value in record.items()
                    if not key.startswith("_")}
    clean_record.setdefault("validation_reports", []).append(str(output))
    clean_record["latest_validation_report"] = str(output)
    clean_record["latest_validation_image_ids"] = report["image_ids"]
    clean_record["probability_maps_dir"] = report["probability_maps_dir"]
    record_path.write_text(json.dumps(clean_record, indent=2), encoding="utf-8")
    return 0


def _command_compare(args: argparse.Namespace) -> int:
    report = compare_experiments(args.experiments)
    report_path = write_comparison_report(report)
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Comparison JSON/CSV/plot saved under {report_path.parent}")
    for row in report["results"]:
        print(f"{row['experiment_id']} {row['model_id']} "
              f"train={row['train_percent']}% val={row['validation_percent']}% "
              f"({row['validation_kind']}) mean defect Dice={row['mean_defect_dice']}")
    return 0


def _command_report(args: argparse.Namespace) -> int:
    if args.experiments:
        ids = args.experiments
    else:
        ids = [row["experiment_id"] for row in discover_experiments()
               if row.get("status") in {"COMPLETED", "RUNNING", "INTERRUPTED"}]
    if len(ids) < 2:
        raise ValueError("At least two experiment records are required for a comparison report")
    args.experiments = ids
    return _command_compare(args)


def _show_queue_status() -> None:
    store = QueueStore()
    recovered = store.recover_stale_jobs()
    if recovered:
        print("Recovered interrupted jobs: " + ", ".join(recovered))
    jobs = store.list_jobs()
    if not jobs:
        print("No experiment jobs are registered.")
        return
    print("EXPERIMENT QUEUE")
    print("-" * 76)
    for job in jobs:
        print(f"{job['experiment_id']:32s} {job['model_id']:4s} "
              f"{job['status']:12s} attempt={job.get('attempts', 0)} "
              f"{job.get('queue_position')}/{job.get('queue_total')}")


def _command_recover(args: argparse.Namespace) -> int:
    store = QueueStore()
    recovered = store.recover_stale_jobs()
    if not recovered:
        print("No stale RUNNING/PAUSED jobs were found.")
        return 0
    for experiment_id in recovered:
        try:
            record = find_experiment(experiment_id)
        except KeyError:
            continue
        directory = Path(record["_directory"])
        record["status"] = "INTERRUPTED"
        (directory / "experiment.json").write_text(
            json.dumps({key: value for key, value in record.items()
                        if not key.startswith("_")}, indent=2), encoding="utf-8")
        status_path = directory / "training_status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["state"] = "INTERRUPTED"
            status["recovered_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds")
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("Interrupted jobs preserved; use `resume --experiment ID` after review.")
    return 0


def _command_history(args: argparse.Namespace) -> int:
    _show_queue_status()
    records = discover_experiments()
    if records:
        print("\nRECORDED EXPERIMENTS")
        for row in records:
            print(f"{row.get('experiment_id')} {row.get('model_id')} "
                  f"{row.get('status')} parent={row.get('parent_experiment')}")
    return 0


def _show_recovery_notice() -> None:
    jobs = QueueStore().list_jobs()
    interrupted = [job for job in jobs if job.get("status") == "INTERRUPTED"]
    stale = [
        job for job in jobs
        if job.get("status") in {"RUNNING", "PAUSED"}
        and not process_is_alive(int(job.get("pid") or -1))
    ]
    candidates = interrupted + stale
    if not candidates:
        return
    print("\nRECOVERY OPTIONS")
    print("-" * 58)
    if stale:
        print("Stale active jobs were detected. Run `python console.py recover` "
              "to mark them interrupted.")
    for job in candidates:
        print(f"{job['experiment_id']} ({job['status']})")
        print(f"  python console.py resume --experiment {job['experiment_id']}")
    print("No job was resumed automatically.")


def _command_benchmark(args: argparse.Namespace) -> int:
    models = _selected_models(args)
    checkpoint_modes = ([True, False] if args.checkpointing == "both"
                        else [args.checkpointing == "on"])
    amp_modes = ([True, False] if args.amp_mode == "both"
                 else [args.amp_mode == "on"])
    channels_last_modes = ([True, False] if args.channels_last == "both"
                           else [args.channels_last == "on"])
    tile_shape = parse_tile_shape(args.tile_shape)
    for model_id in models:
        variants = build_variant_matrix(
            model_id, args.batch_sizes, args.workers, checkpoint_modes,
            amp_modes, channels_last_modes)
        print(f"{model_id}: {len(variants)} one-factor benchmark profiles")
        for index, variant in enumerate(variants, 1):
            print(f"  {index:02d}: batch={variant['batch_size']} "
                  f"effective~{variant['effective_batch_size']} "
                  f"workers={variant['workers']} "
                  f"checkpoint={variant['gradient_checkpointing']} "
                  f"amp={variant['amp']} channels_last={variant['channels_last']} "
                  f"pin={variant['pin_memory']} persistent={variant['persistent_workers']}")
    if args.dry_run:
        print("DRY RUN: no CUDA context, model forward/backward, or GPU benchmark was run.")
        return 0
    info = _gpu_info()
    if not info["available"]:
        raise RuntimeError("CUDA is unavailable; no benchmark was executed.")
    with ExperimentLock():
        report_path = run_gpu_benchmark(
            models, batch_sizes=args.batch_sizes, worker_counts=args.workers,
            checkpoint_modes=checkpoint_modes, amp_modes=amp_modes,
            channels_last_modes=channels_last_modes,
            max_batches=args.max_batches, train_percent=args.train_percent,
            tile_shape=tile_shape)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    passed = [item for item in report["results"] if item.get("status") == "passed"]
    safe = [item for item in passed
            if item.get("peak_reserved_gib", float("inf"))
            <= report["total_vram_gib"] * 0.85]
    if safe:
        recommended = max(
            safe, key=lambda row: row["end_to_end_samples_per_second"])
        print(f"Highest end-to-end throughput with >=15% VRAM headroom: "
              f"{recommended['model_id']} batch={recommended['batch_size']} "
              f"workers={recommended['workers']} "
              f"{recommended['end_to_end_samples_per_second']:.2f} samples/s")
    print(f"Benchmark record: {report_path}")
    return 0


def _command_optimize(args: argparse.Namespace) -> int:
    models = _selected_models(args)
    batch_sizes = build_batch_size_sweep(args.max_batch_size)
    tile_shape = parse_tile_shape(args.tile_shape)
    if args.max_batches < 1 or args.epochs < 1:
        raise ValueError("--max-batches and --epochs must be positive")
    for label, percentage in (
            ("--train-percent", args.train_percent),
            ("--val-percent", args.val_percent)):
        if not math.isfinite(percentage) or not 0 < percentage <= 100:
            raise ValueError(f"{label} must be greater than 0 and at most 100")
    if not math.isfinite(args.empty_fraction) or not 0 <= args.empty_fraction <= 1:
        raise ValueError("--empty-fraction must be between 0 and 1")
    if not 0 < args.headroom < 0.5:
        raise ValueError("--headroom must be greater than 0 and less than 0.5")
    if any(worker < 0 for worker in args.workers):
        raise ValueError("--workers values cannot be negative")
    if any(factor < 1 for factor in args.prefetch_factors):
        raise ValueError("--prefetch-factors values must be positive")
    for model_id in models:
        config = resolve_experiment_config(model_id, {})
        training = config["training"]
        workers = int(config["data"]["num_workers"])
        baseline_batch = int(training["batch_size"])
        baseline_effective = (
            baseline_batch * int(training["gradient_accumulation_steps"]))
        print(f"{model_id}: baseline micro-batch={baseline_batch}, "
              f"effective batch={baseline_effective}, workers={workers}")
        print(f"  Candidate micro-batches: {', '.join(map(str, batch_sizes))}")
        print("  Optimized candidates enable AMP, channels-last, cuDNN benchmarking, "
              "pinned memory, and accumulation 1 when the selected physical batch "
              "preserves the original effective batch.")
    print(f"Profile subset: train {args.train_percent:g}%, "
          f"validation {args.val_percent:g}%; empty tiles retained: "
          f"{args.empty_fraction:.0%}; target VRAM headroom: "
          f"{args.headroom:.0%}")
    print(f"DataLoader workers: {args.workers}; "
          f"prefetch factors: {args.prefetch_factors}; "
          f"measured batches/window: {args.max_batches}")
    if args.dry_run:
        print("DRY RUN: no CUDA context, data loading, backward pass, optimizer "
              "update, or benchmark was run.")
        return 0

    info = _gpu_info()
    if not info["available"]:
        raise RuntimeError("CUDA is unavailable; no optimization benchmark was run.")
    if info["free_gib"] < info["total_gib"] * args.headroom:
        print("WARNING: Current free VRAM is below the requested headroom; "
              "profiles may be rejected or recover from CUDA out-of-memory.")
    print("This explicit optimization run performs temporary backward passes "
          "and optimizer updates, saves no model checkpoints, and never uses "
          "the test split.")
    with ExperimentLock():
        report_path = run_gpu_optimization(
            models,
            max_batch_size=args.max_batch_size,
            max_batches=args.max_batches,
            train_percent=args.train_percent,
            val_percent=args.val_percent,
            tile_shape=tile_shape,
            worker_counts=args.workers,
            prefetch_factors=args.prefetch_factors,
            headroom_fraction=args.headroom,
            empty_fraction=args.empty_fraction,
            epochs=args.epochs,
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("\nGPU OPTIMIZATION COMPARISON")
    print("-" * 72)
    for result in report["models"]:
        speedup = result.get("speedup_factor")
        print(f"{result['model_id']}: {result['status']}")
        print(f"  Original throughput: "
              f"{result.get('original_end_to_end_samples_per_second')} samples/s")
        print(f"  Optimized throughput: "
              f"{result.get('optimized_end_to_end_samples_per_second')} samples/s")
        print(f"  Speedup: {speedup:.2f}x" if speedup is not None
              else "  Speedup: unavailable (original profile did not complete)")
        print(f"  Peak reserved VRAM: "
              f"{result.get('optimized_peak_reserved_gib')} GiB")
        print(f"  Pipeline verdict: original "
              f"{result.get('original_pipeline_verdict')} -> optimized "
              f"{result.get('optimized_pipeline_verdict')}")
        print(f"  Loader wait/profile: "
              f"{result.get('optimized_data_wait_seconds_per_batch')}s per batch; "
              f"GPU utilization {result.get('optimized_gpu_utilization_percent')}%")
        print(f"  Revised full-data duration: "
              f"{result.get('revised_training_duration_hours')} hours "
              f"for {result.get('estimated_epochs')} epochs")
        if result.get("recommendation_path"):
            print(f"  Saved recommendation: {result['recommendation_path']}")
    print(f"Comparison report: {report_path}")
    print(f"CSV comparison: {report_path.with_suffix('.csv')}")
    print(f"Thermal/clock telemetry: {report.get('hardware_stats_path')}")
    return 0


def _command_profile(args: argparse.Namespace) -> int:
    models = _selected_models(args)
    if args.batches < 1:
        raise ValueError("--batches must be positive")
    if args.workers is not None and args.workers < 0:
        raise ValueError("--workers cannot be negative")
    for label, percent in (
            ("--train-percent", args.train_percent),
            ("--val-percent", args.val_percent)):
        if not math.isfinite(percent) or not 0 < percent <= 100:
            raise ValueError(f"{label} must be greater than 0 and at most 100")
    print("PIPELINE PROFILE PLAN")
    print("Measures real DataLoader wait/H2D/forward/backward/optimizer time,")
    print("then replays a fixed batch already resident on the GPU.")
    print("Samples utilization, temperature, SM clock, power state, and throttling.")
    print("Models: " + ", ".join(models))
    print(f"Subset: train {args.train_percent:g}%, validation "
          f"{args.val_percent:g}%; batches after warmup: {args.batches}")
    if args.dry_run:
        print("DRY RUN: no CUDA context, DataLoader, model, backward pass, "
              "optimizer update, or profiling was run.")
        return 0
    info = _gpu_info()
    if not info["available"]:
        raise RuntimeError("CUDA is unavailable; no profiler was executed.")
    print("Preflight: connect AC power, select the High Performance power plan, "
          "and close other GPU-intensive applications.")
    with ExperimentLock():
        report_path = run_pipeline_profile(
            models,
            train_percent=args.train_percent,
            val_percent=args.val_percent,
            batches=args.batches,
            workers=args.workers,
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for result in report["models"]:
        print(f"{result['model_id']}: {result['verdict']}")
        print(f"  DataLoader samples/s: "
              f"{result['dataloader_samples_per_second']:.2f}")
        print(f"  Fixed-GPU samples/s: "
              f"{result['fixed_gpu_samples_per_second']:.2f}")
        print(f"  Loader wait/batch: "
              f"{result['loader_wait_seconds_per_batch']:.4f}s")
        print(f"  GPU compute/batch: "
              f"{result['gpu_compute_seconds_per_batch']:.4f}s")
        print(f"  Mean sampled GPU utilization: "
              f"{result['mean_gpu_utilization_percent']}")
    print(f"Profile report: {report_path}")
    print(f"Hardware telemetry: {report['hardware_stats_path']}")
    return 0


def _command_build_cache(args: argparse.Namespace) -> int:
    tile_shape = parse_tile_shape(args.tile)
    if args.stride is None:
        stride = tile_shape
    else:
        stride = parse_tile_shape(args.stride)
    config = resolve_experiment_config("M04", {
        "tile_shape": tile_shape,
        "clahe": args.clahe,
    })
    plan = plan_tile_cache(
        config, tile_shape=tile_shape, stride=stride, clahe=args.clahe,
        disk_margin=args.disk_margin)
    print("OFFLINE TILE CACHE PLAN (train + validation only)")
    print(f"Tile / stride: {plan['tile_shape']} / {plan['stride']}")
    print(f"Images: train {plan['train_images']}, validation "
          f"{plan['validation_images']}; tiles {plan['tile_count']}")
    print(f"Estimated arrays: {plan['estimated_array_bytes'] / 1024 ** 3:.2f} GiB")
    print(f"Required including margin: "
          f"{plan['required_bytes_with_margin'] / 1024 ** 3:.2f} GiB")
    print(f"Free disk: {plan['free_bytes'] / 1024 ** 3:.2f} GiB")
    print(f"Cache key: {plan['cache_key']}")
    if not plan["sufficient_space"]:
        raise OSError("Insufficient free disk space for the estimated tile cache.")
    if args.dry_run:
        print("DRY RUN: no image/mask tiles were read and no cache files were written.")
        return 0
    path, result = build_tile_cache(
        config, tile_shape=tile_shape, stride=stride, clahe=args.clahe,
        disk_margin=args.disk_margin)
    print(f"Cache {result['state']}: {path}")
    print(f"Tiles: {result['tile_count']}")
    print("Only train and validation files were cached; test split was not opened.")
    return 0


def _command_hardware(args: argparse.Namespace) -> int:
    show_system_info()
    return 0


def _command_configs(args: argparse.Namespace) -> int:
    directory = PROJECT_ROOT / "experiments" / "configurations"
    directory.mkdir(parents=True, exist_ok=True)
    if args.config_action == "list":
        print("Registered model configs:")
        for model_id, path in MODEL_CONFIGS.items():
            print(f"  {model_id}: {path}")
        for path in sorted(directory.glob("*.yaml")):
            print(f"  saved: {path.relative_to(PROJECT_ROOT)}")
        return 0
    if args.config_action == "show":
        path = Path(args.path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Config not found: {path}")
        print(path.read_text(encoding="utf-8"))
        return 0
    if not args.name:
        raise ValueError("configs save requires --name")
    overrides = _experiment_overrides(args)
    config = resolve_experiment_config(
        args.model, overrides, config_path=args.base_config)
    config.setdefault("experiment", {})["name"] = args.name or args.model.lower()
    output = directory / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', args.name or args.model.lower())}.yaml"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite saved config: {output}")
    output.write_text(config_yaml(config), encoding="utf-8")
    print(f"Saved resolved model configuration to {output}")
    return 0


def _command_stats(args: argparse.Namespace) -> int:
    show_dataset_statistics()
    return 0


def _command_configure(args: argparse.Namespace | None = None) -> int:
    model_id = input("Select model (M01/M02/M03/M04) [M04]: ").strip().upper() or "M04"
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {model_id!r}")
    base_config = resolve_experiment_config(model_id, {})
    base_training = base_config["training"]
    base_data = base_config["data"]
    defaults = {
        "epochs": 10,
        "train_percent": 40,
        "val_percent": 100,
        "batch_size": base_training["batch_size"],
        "lr": base_training["lr"],
        "gradient_accumulation_steps": base_training["gradient_accumulation_steps"],
        "workers": base_data["num_workers"],
        "seed": base_training["seed"],
        "freeze_encoder_epochs": base_training["freeze_encoder_epochs"],
        "patience": base_training["early_stopping_patience"],
        "optimizer": base_training["optimizer"],
        "loss": base_training["loss"],
        "tile_shape": "x".join(str(value) for value in base_data["tile_shape"]),
        "augmentation": base_training["augmentation"],
        "amp": base_training["amp"],
        "gradient_checkpointing": base_config["model"]["gradient_checkpointing"],
        "early_stopping": base_training["early_stopping"],
        "rare_sampling": base_training["rare_sampling"],
        "clahe": base_data["use_clahe"],
    }

    def ask_int(label: str, key: str) -> None:
        value = input(f"{label} [{defaults[key]}]: ").strip()
        if value:
            defaults[key] = int(value)

    def ask_float(label: str, key: str) -> None:
        value = input(f"{label} [{defaults[key]}]: ").strip()
        if value:
            defaults[key] = float(value)

    def ask_bool(label: str, key: str) -> None:
        default = bool(defaults[key])
        prompt = "[Y/n]" if default else "[y/N]"
        value = input(f"{label}? {prompt}: ").strip().lower()
        if value:
            if value in {"y", "yes"}:
                defaults[key] = True
            elif value in {"n", "no"}:
                defaults[key] = False
            else:
                raise ValueError(f"Answer {label!r} with yes or no")

    ask_int("Epochs", "epochs")
    ask_float("Training percentage", "train_percent")
    ask_float("Validation percentage", "val_percent")
    ask_int("Batch size", "batch_size")
    ask_float("Learning rate", "lr")
    ask_int("Gradient accumulation", "gradient_accumulation_steps")
    ask_int("DataLoader workers", "workers")
    ask_int("Encoder freeze epochs", "freeze_encoder_epochs")
    ask_int("Early-stopping patience", "patience")
    defaults["optimizer"] = input("Optimizer [AdamW/Adam/SGD, AdamW]: ").strip() or "AdamW"
    defaults["loss"] = input("Loss [bce_dice/bce/dice/focal/tversky/focal_tversky]: ").strip() or "bce_dice"
    defaults["tile_shape"] = input("Tile shape [256x256/256x512/256x800]: ").strip() or "256x256"
    defaults["augmentation"] = input("Augmentation [none/weak/medium/strong]: ").strip() or "medium"
    ask_bool("Enable mixed precision", "amp")
    ask_bool("Enable gradient checkpointing", "gradient_checkpointing")
    ask_bool("Enable early stopping", "early_stopping")
    ask_bool("Enable rare-class sampling", "rare_sampling")
    ask_bool("Enable CLAHE", "clahe")
    defaults["name"] = input("Experiment name [interactive_trial]: ").strip() or "interactive_trial"
    plan = plan_experiment(model_id, defaults)
    plan["estimate"] = estimate_experiment(
        plan["config"], plan["train_selection"], plan["validation_selection"],
        available_vram_gib=_available_vram())
    _display_plans([plan])
    action = input("Save config (S), execute (E), modify (M), or cancel (C)? [C]: ").strip().lower()
    if action in {"s", "save"}:
        directory = PROJECT_ROOT / "experiments" / "configurations"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{plan['experiment_id']}.yaml"
        path.write_text(config_yaml(plan["config"]), encoding="utf-8")
        print(f"Saved {path}")
        return 0
    if action in {"e", "execute"}:
        return _execute_plans([plan], "interactive")
    if action in {"m", "modify"}:
        return _command_configure()
    print("No configuration was saved and no training was started.")
    return 0


def _menu() -> int:
    _show_recovery_notice()
    while True:
        print("\n" + "=" * 58)
        print("       STEEL SURFACE DEFECT DETECTION")
        print("       EXPERIMENT MANAGEMENT CONSOLE")
        print("=" * 58)
        show_system_info()
        print("\n01. View registered models")
        print("02. View dataset statistics")
        print("03. Configure new experiment")
        print("04. Benchmark GPU performance")
        print("05. Train single model")
        print("06. Train multiple selected models")
        print("07. Train all models sequentially")
        print("08. Resume interrupted training")
        print("09. View training queue")
        print("10. Evaluate trained model (validation only)")
        print("11. Compare model performance")
        print("12. View experiment history")
        print("13. Generate performance reports")
        print("14. View hardware utilization")
        print("15. Estimate training duration")
        print("16. Manage saved configurations")
        print("17. Exit")
        choice = input("Select an option: ").strip()
        if choice == "1" or choice == "01":
            show_models()
        elif choice == "2" or choice == "02":
            show_dataset_statistics()
        elif choice == "3" or choice == "03":
            _command_configure()
        elif choice == "4" or choice == "04":
            model_id = input("Model ID or ALL: ").strip().upper()
            argv = ["benchmark", "--all"] if model_id == "ALL" else [
                "benchmark", "--model", model_id]
            argv.append("--dry-run")
            main(argv)
            if input("Run the actual GPU benchmark now? [y/N]: ").strip().lower() in {"y", "yes"}:
                argv.remove("--dry-run")
                main(argv)
        elif choice == "5" or choice == "05":
            model_id = input("Model ID: ").strip().upper()
            parsed = arg_parser().parse_args(["train", "--model", model_id, "--dry-run"])
            _command_train(parsed)
            if input("Review and start this experiment now? [y/N]: ").strip().lower() in {"y", "yes"}:
                parsed.dry_run = False
                _command_train(parsed)
        elif choice == "6" or choice == "06":
            models = input("Model IDs separated by spaces: ").strip().upper().split()
            parsed = arg_parser().parse_args(["train", "--models", *models])
            if input("Review and start these sequential experiments? [y/N]: ").strip().lower() in {"y", "yes"}:
                _command_train(parsed)
        elif choice == "7" or choice == "07":
            parsed = arg_parser().parse_args(["train", "--all"])
            if input("Review and start all four sequential experiments? [y/N]: ").strip().lower() in {"y", "yes"}:
                _command_train(parsed)
        elif choice == "8" or choice == "08":
            experiment_id = input("Experiment ID: ").strip()
            parsed = argparse.Namespace(experiment=experiment_id, dry_run=True)
            _command_resume(parsed)
            if input("Resume this interrupted experiment now? [y/N]: ").strip().lower() in {"y", "yes"}:
                _command_resume(argparse.Namespace(experiment=experiment_id, dry_run=False))
        elif choice == "9" or choice == "09":
            _show_queue_status()
        elif choice == "10":
            experiment_id = input("Experiment ID: ").strip()
            _command_evaluate(argparse.Namespace(
                experiment=experiment_id, checkpoint=None, batch_size=4,
                max_images=None, save_probabilities=False, dry_run=True))
            if input("Run validation inference now? [y/N]: ").strip().lower() in {"y", "yes"}:
                _command_evaluate(argparse.Namespace(
                    experiment=experiment_id, checkpoint=None, batch_size=4,
                    max_images=None, save_probabilities=False, dry_run=False))
        elif choice == "11":
            ids = input("Experiment IDs separated by spaces: ").strip().split()
            _command_compare(argparse.Namespace(experiments=ids))
        elif choice == "12":
            _command_history(argparse.Namespace())
        elif choice == "13":
            ids = input("Experiment IDs (blank = all available): ").strip().split()
            _command_report(argparse.Namespace(experiments=ids))
        elif choice == "14":
            _command_hardware(argparse.Namespace())
        elif choice == "15":
            model_id = input("Model ID: ").strip().upper()
            parsed = arg_parser().parse_args(["estimate", "--model", model_id])
            _command_estimate(parsed)
        elif choice == "16":
            _command_configs(argparse.Namespace(config_action="list"))
        elif choice == "17":
            print("Exiting. No experiment was started unless you explicitly confirmed it.")
            return 0
        else:
            print("Choose a menu number from 01 through 17.")


def arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Centralized, manual-only experiment console; no work starts on launch.")
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("train", help="Prepare and explicitly start one or more models")
    _add_common_experiment_options(train)
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--queue-name")
    train.add_argument(
        "--optimized", action="store_true",
        help="Apply this model's saved GPU optimization recommendation; explicit options override it")

    queue = sub.add_parser("queue", help="Load sequential jobs from a YAML queue")
    queue.add_argument("--config")
    queue.add_argument("--dry-run", action="store_true")
    queue.add_argument("--status", action="store_true")

    benchmark = sub.add_parser("benchmark", help="User-triggered GPU throughput/memory profiles")
    group = benchmark.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str.upper, choices=sorted(MODEL_REGISTRY))
    group.add_argument("--models", nargs="+", type=str.upper,
                       choices=sorted(MODEL_REGISTRY))
    group.add_argument("--all", action="store_true")
    benchmark.add_argument("--batch-sizes", nargs="+", type=int, default=[2, 4, 8, 12, 16])
    benchmark.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4])
    benchmark.add_argument("--checkpointing", choices=("both", "on", "off"), default="both")
    benchmark.add_argument("--amp-mode", choices=("both", "on", "off"), default="both")
    benchmark.add_argument("--channels-last", choices=("both", "on", "off"), default="both")
    benchmark.add_argument("--max-batches", type=int, default=20)
    benchmark.add_argument("--train-percent", type=float, default=5.0)
    benchmark.add_argument("--tile-shape", default="256x256")
    benchmark.add_argument("--dry-run", action="store_true")

    profile = sub.add_parser(
        "profile",
        help="Explicitly profile DataLoader versus fixed-GPU training throughput")
    group = profile.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str.upper, choices=sorted(MODEL_REGISTRY))
    group.add_argument("--models", nargs="+", type=str.upper,
                       choices=sorted(MODEL_REGISTRY))
    group.add_argument("--all", action="store_true")
    profile.add_argument("--train-percent", type=float, default=5.0)
    profile.add_argument("--val-percent", type=float, default=10.0)
    profile.add_argument("--batches", type=int, default=20)
    profile.add_argument("--workers", type=int)
    profile.add_argument("--dry-run", action="store_true")

    build_cache = sub.add_parser(
        "build-cache", help="Precompute a resumable train/validation tile cache")
    build_cache.add_argument("--tile", default="256x256")
    build_cache.add_argument(
        "--stride",
        help="Non-overlapping tile stride; defaults to the tile dimensions")
    build_cache.add_argument("--clahe", action=argparse.BooleanOptionalAction,
                             default=None)
    build_cache.add_argument("--disk-margin", type=float, default=1.15)
    build_cache.add_argument("--dry-run", action="store_true",
                             help="Estimate disk use without reading tiles or writing cache")

    optimize = sub.add_parser(
        "optimize",
        help="Explicitly profile optimizer-aware GPU throughput and save per-model settings")
    group = optimize.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=str.upper, choices=sorted(MODEL_REGISTRY))
    group.add_argument("--models", nargs="+", type=str.upper,
                       choices=sorted(MODEL_REGISTRY))
    group.add_argument("--all", action="store_true")
    optimize.add_argument("--max-batch-size", type=int, default=512,
                          help="Largest candidate; higher sizes stop after OOM/unsafe VRAM")
    optimize.add_argument("--max-batches", type=int, default=20,
                          help="Measured micro-batches per profile window")
    optimize.add_argument("--train-percent", type=float, default=5.0)
    optimize.add_argument("--val-percent", type=float, default=10.0)
    optimize.add_argument("--empty-fraction", type=float, default=0.15,
                          help="Ground-truth-empty tile fraction retained per epoch")
    optimize.add_argument("--epochs", type=int, default=40,
                          help="Epoch count used for revised full-data duration estimates")
    optimize.add_argument("--workers", nargs="+", type=int, default=[2, 4, 6])
    optimize.add_argument("--prefetch-factors", nargs="+", type=int, default=[1, 2, 4])
    optimize.add_argument("--headroom", type=float, default=0.10,
                          help="Minimum target free VRAM fraction, from 0 to 0.5")
    optimize.add_argument("--tile-shape", default="256x256")
    optimize.add_argument("--dry-run", action="store_true",
                          help="Show candidate configurations without CUDA work")

    estimate = sub.add_parser("estimate", help="Resolve subset, tile count, runtime, and memory")
    _add_common_experiment_options(estimate)
    estimate.add_argument("--probability-storage-images", type=int)
    estimate.add_argument("--optimized", action="store_true",
                          help="Use saved model-specific GPU settings when resolving the estimate")

    resume = sub.add_parser("resume", help="Restore an interrupted experiment")
    resume.add_argument("--experiment", required=True)
    resume.add_argument("--dry-run", action="store_true")

    extend = sub.add_parser("extend", help="Continue a completed experiment in a linked child")
    extend.add_argument("--experiment", required=True)
    extend.add_argument("--additional-epochs", required=True, type=int)
    extend.add_argument("--scheduler-policy", choices=("restart", "continue"), default="restart")
    extend.add_argument("--dry-run", action="store_true")

    finetune = sub.add_parser("finetune", help="Create a linked child using a parent checkpoint")
    finetune.add_argument("--from", dest="parent", required=True)
    _add_common_experiment_options(finetune, include_model=False)
    finetune.add_argument("--dry-run", action="store_true")

    pause = sub.add_parser("pause", help="Pause at the next epoch checkpoint")
    pause.add_argument("--experiment", required=True)
    cancel = sub.add_parser("cancel", help="Request cancellation at the next safe checkpoint")
    cancel.add_argument("--experiment", required=True)
    watch = sub.add_parser("watch", help="Watch live experiment status")
    watch.add_argument("--experiment", required=True)
    watch.add_argument("--interval", type=int, default=2)

    evaluate = sub.add_parser("evaluate", help="Evaluate a checkpoint on validation images only")
    evaluate.add_argument("--experiment", required=True)
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--batch-size", type=int, default=4)
    evaluate.add_argument("--max-images", type=int)
    evaluate.add_argument("--save-probabilities", action="store_true")
    evaluate.add_argument("--dry-run", action="store_true")

    compare = sub.add_parser("compare", help="Compare records and paired validation metrics")
    compare.add_argument("--experiments", nargs="+", required=True)
    report = sub.add_parser("report", help="Generate JSON, CSV, and comparison visualization")
    report.add_argument("--experiments", nargs="*")

    sub.add_parser("models", help="List registered models")
    sub.add_parser("stats", help="Show image-level split statistics")
    sub.add_parser("hardware", help="Show actual hardware/system information")
    sub.add_parser("history", help="Show queue and experiment history")
    sub.add_parser("recover", help="Mark stale jobs interrupted without restarting them")
    configs = sub.add_parser("configs", help="List, show, or save model configurations")
    config_sub = configs.add_subparsers(dest="config_action", required=True)
    config_sub.add_parser("list")
    show = config_sub.add_parser("show")
    show.add_argument("path")
    save = config_sub.add_parser("save")
    save.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    save.add_argument("--base-config")
    _add_common_experiment_options(save, include_model=False)

    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        return _menu()
    parser = arg_parser()
    args = parser.parse_args(arguments)
    if args.command is None:
        parser.print_help()
        return 0
    commands = {
        "train": _command_train,
        "queue": _command_queue,
        "estimate": _command_estimate,
        "resume": _command_resume,
        "extend": _command_extend,
        "finetune": _command_finetune,
        "benchmark": _command_benchmark,
        "optimize": _command_optimize,
        "profile": _command_profile,
        "build-cache": _command_build_cache,
        "pause": _command_pause,
        "cancel": _command_cancel,
        "watch": _command_watch,
        "evaluate": _command_evaluate,
        "compare": _command_compare,
        "report": _command_report,
        "models": lambda _: (show_models() or 0),
        "stats": _command_stats,
        "hardware": _command_hardware,
        "history": _command_history,
        "recover": _command_recover,
        "configs": _command_configs,
    }
    try:
        return commands[args.command](args)
    except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

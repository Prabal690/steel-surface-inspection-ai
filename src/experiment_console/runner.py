"""Prepare isolated experiment artifacts and execute explicitly requested jobs."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.experiment_console.config import config_yaml, resolve_experiment_config
from src.experiment_console.estimates import estimate_experiment
from src.experiment_console.selection import (
    save_selection_manifest,
    select_split,
    tile_rows_for_selection,
)
from src.experiment_console.state import (
    ExperimentLock,
    QueueStore,
    atomic_json,
    write_control_file,
)


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_")
    if not slug:
        raise ValueError("Experiment name must contain at least one letter or number")
    return slug[:48]


def new_experiment_id(model_id: str, name: str | None = None) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{_safe_slug(name)}" if name else ""
    return f"EXP_{stamp}_{model_id}{suffix}_{uuid.uuid4().hex[:4]}"


def plan_experiment(model_id: str, overrides: dict[str, Any] | None = None,
                    config_path: str | Path | None = None,
                    experiment_id: str | None = None,
                    output_dir: str | Path | None = None,
                    parent_experiment: str | None = None) -> dict[str, Any]:
    overrides = dict(overrides or {})
    config = resolve_experiment_config(model_id, overrides, config_path)
    if not config.get("data", {}).get("splits_csv"):
        config["data"]["splits_csv"] = "data/processed/splits.csv"
    train_cfg, data_cfg = config["training"], config["data"]
    model_id = config["model"]["id"]
    name = config.get("experiment", {}).get("name") or overrides.get("name")
    experiment_id = experiment_id or new_experiment_id(model_id, name)
    output_group = "pilot_runs" if overrides.get("pilot") else "experiments"
    output_dir = Path(output_dir) if output_dir else (
        PROJECT_ROOT / "outputs" / output_group / model_id / experiment_id)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    tile_shape = tuple(data_cfg["tile_shape"])
    image_shape = tuple(data_cfg["image_shape"])
    splits_csv = data_cfg["splits_csv"]
    train_selection = select_split(
        splits_csv, "train", float(data_cfg["train_percent"]),
        int(train_cfg["seed"]), tile_shape, image_shape)
    val_selection = select_split(
        splits_csv, "val", float(data_cfg["val_percent"]),
        int(train_cfg["seed"]), tile_shape, image_shape)
    train_rows = tile_rows_for_selection(
        data_cfg["tiles_csv"], train_selection, "train")
    val_rows = tile_rows_for_selection(data_cfg["tiles_csv"], val_selection, "val")
    train_selection["selected_tiles"] = len(train_rows)
    val_selection["selected_tiles"] = len(val_rows)
    data_cfg["selection_manifest"] = str(output_dir / "dataset_selection.json")
    config["experiment"] = {
        "name": _safe_slug(name or experiment_id),
        "experiment_id": experiment_id,
        "parent_experiment": parent_experiment,
    }
    return {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "output_dir": str(output_dir),
        "config": config,
        "train_selection": train_selection,
        "validation_selection": val_selection,
        "estimate": None,
        "parent_experiment": parent_experiment,
        "config_path": str(output_dir / "resolved_config.yaml"),
        "selection_manifest": str(output_dir / "dataset_selection.json"),
        "control_file": str(output_dir / "control.json"),
        "checkpoint": None,
        "resume_mode": None,
        "additional_epochs": None,
        "scheduler_policy": None,
        "allow_weight_download": bool(overrides.get("allow_weight_download", False)),
    }


def estimate_plan(plan: dict[str, Any], available_vram_gib: float | None = None
                  ) -> dict[str, Any]:
    result = estimate_experiment(
        plan["config"], plan["train_selection"], plan["validation_selection"],
        available_vram_gib=available_vram_gib)
    plan["estimate"] = result
    return result


def display_plan(plan: dict[str, Any]) -> None:
    config = plan["config"]
    model_id = plan["model_id"]
    train_selection = plan["train_selection"]
    val_selection = plan["validation_selection"]
    print("\nRESOLVED EXPERIMENT CONFIGURATION")
    print("-" * 58)
    print(f"Experiment             : {plan['experiment_id']}")
    from src.models import MODEL_REGISTRY
    print(f"Model                  : {model_id} - {MODEL_REGISTRY[model_id]['name']}")
    print(f"Epochs                 : {config['training']['epochs']}")
    print(f"Train / validation     : {config['data']['train_percent']}% / "
          f"{config['data']['val_percent']}%")
    print(f"Batch x accumulation   : {config['training']['batch_size']} x "
          f"{config['training']['gradient_accumulation_steps']}")
    print(f"Optimizer / LR         : {config['training']['optimizer']} / "
          f"{config['training']['lr']}")
    print(f"Loss                   : {config['training']['loss']}")
    print(f"Tile height x width    : "
          f"{config['data']['tile_shape'][0]} x {config['data']['tile_shape'][1]}")
    print(f"AMP / checkpointing    : {config['training']['amp']} / "
          f"{config['model']['gradient_checkpointing']}")
    print(f"Encoder freeze epochs  : {config['training']['freeze_encoder_epochs']}")
    print(f"Early stopping         : {config['training']['early_stopping']} "
          f"(patience {config['training']['early_stopping_patience']})")
    print(f"Workers / CLAHE        : {config['data']['num_workers']} / "
          f"{config['data']['use_clahe']}")
    print(f"Augmentation / rare    : {config['training']['augmentation']} / "
          f"{config['training']['rare_sampling']}")
    print(f"Seed                   : {config['training']['seed']}")
    print(f"Experiment directory   : {plan['output_dir']}")
    print("\nDATASET SELECTION")
    print("-" * 58)
    print(f"Available training     : {train_selection['available_images']}")
    print(f"Selected training      : {train_selection['selected_images']} images, "
          f"{train_selection['selected_tiles']} tiles")
    if plan.get("estimate"):
        estimate = plan["estimate"]
        print(f"Training tiles/epoch est: "
              f"{estimate.get('effective_training_tiles_per_epoch', train_selection['selected_tiles'])} "
              f"after retaining {estimate.get('empty_fraction', 0.15):.0%} of empty tiles")
        if not estimate.get("empty_sampling_verified_from_masks", False):
            print(f"  Count basis: {estimate.get('empty_sampling_estimate_source')}; "
                  "training preflight verifies the exact ground-truth count.")
    print(f"Validation             : {val_selection['selected_images']} images, "
          f"{val_selection['selected_tiles']} tiles "
          f"({val_selection['requested_percent']}%)")
    for key, count in train_selection["class_positive_images"].items():
        print(f"{key} support            : {count} positive images")
    print(f"Normal / defective     : {train_selection['normal_images']} / "
          f"{train_selection['defective_images']}")
    print("Test dataset           : reserved; not selected")
    if train_selection["warnings"] or val_selection["warnings"]:
        print("Warnings:")
        for warning in dict.fromkeys(
                train_selection["warnings"] + val_selection["warnings"]):
            print(f"  - {warning}")
    if plan.get("estimate"):
        estimate = plan["estimate"]
        from src.experiment_console.estimates import format_duration
        print("\nTRAINING ESTIMATE")
        print("-" * 58)
        print(f"Time per epoch         : "
              f"{format_duration(estimate['estimated_seconds_per_epoch'])}")
        print(f"Total at requested epochs: "
              f"{format_duration(estimate['estimated_total_seconds'])}")
        print(f"Earliest configured stop: "
              f"{format_duration(estimate['estimated_earliest_stop_seconds'])}")
        print(f"Estimated allocated VRAM: "
              f"{estimate['estimated_vram_allocated_gib']:.2f} GiB")
        if (estimate.get("available_vram_gib")
                and estimate["estimated_vram_allocated_gib"]
                > estimate["available_vram_gib"] * 0.85):
            print("WARNING: estimated allocation leaves less than 15% VRAM headroom; "
                  "reduce batch/tile size or run an explicit benchmark.")
        print(f"Estimate basis         : {estimate['confidence']}")
        print(f"Expected completion    : {estimate['expected_completion']}")
    print("-" * 58)


def materialize_plan(plan: dict[str, Any]) -> None:
    output_dir = Path(plan["output_dir"])
    if output_dir.exists():
        raise FileExistsError(
            f"Experiment directory already exists; refusing to overwrite: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    save_selection_manifest(
        plan["selection_manifest"], plan["train_selection"],
        plan["validation_selection"])
    Path(plan["config_path"]).write_text(
        config_yaml(plan["config"]), encoding="utf-8")
    write_control_file(plan["control_file"], "run")
    atomic_json(output_dir / "plan.json", {
        "experiment_id": plan["experiment_id"],
        "model_id": plan["model_id"],
        "status": "PENDING",
        "parent_experiment": plan.get("parent_experiment"),
        "estimate": plan.get("estimate"),
        "selection_manifest": plan["selection_manifest"],
        "test_split_used": False,
    })


def _cached_pretrained_weights(model_id: str) -> bool:
    """Check local Torch and Hugging Face snapshots without accessing the network."""
    import torch

    model_caches = {
        "M01": {
            "filename_tokens": ("resnet34",),
            "hf_repositories": ("models--smp-hub--resnet34.imagenet",),
        },
        "M02": {
            "filename_tokens": ("efficientnet_b0", "timm-efficientnet-b0"),
            "hf_repositories": (
                "models--smp-hub--timm-efficientnet-b0.imagenet",),
        },
        "M03": {
            "filename_tokens": ("efficientnet_b0", "timm-efficientnet-b0"),
            "hf_repositories": (
                "models--smp-hub--timm-efficientnet-b0.imagenet",),
        },
        "M04": {
            "filename_tokens": ("resnet18",),
            "hf_repositories": ("models--smp-hub--resnet18.imagenet",),
        },
    }[model_id]
    weight_suffixes = {".bin", ".ckpt", ".msgpack", ".pt", ".pth", ".safetensors"}

    def is_weight_file(path: Path) -> bool:
        try:
            # is_file/stat follow HF snapshot symlinks; reject dangling/empty cache entries.
            return (path.suffix.lower() in weight_suffixes
                    and path.is_file() and path.stat().st_size > 0)
        except OSError:
            return False

    torch_cache = Path(torch.hub.get_dir()) / "checkpoints"
    if torch_cache.is_dir():
        for path in torch_cache.iterdir():
            if (any(token in path.name.lower()
                    for token in model_caches["filename_tokens"])
                    and is_weight_file(path)):
                return True

    hf_cache_roots = []
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
                     "TRANSFORMERS_CACHE"):
        value = os.environ.get(variable)
        if value:
            hf_cache_roots.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hf_cache_roots.append(Path(hf_home).expanduser() / "hub")
    hf_cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        hf_cache_roots.append(Path(HF_HUB_CACHE))
    except ImportError:
        pass

    unique_roots = {path.resolve(strict=False) for path in hf_cache_roots}
    for cache_root in unique_roots:
        if not cache_root.is_dir():
            continue
        for repository in model_caches["hf_repositories"]:
            snapshots = cache_root / repository / "snapshots"
            if not snapshots.is_dir():
                continue
            for snapshot in snapshots.iterdir():
                if snapshot.is_dir():
                    for path in snapshot.rglob("*"):
                        if is_weight_file(path):
                            return True
    return False


def _preflight_job(job: dict[str, Any]) -> None:
    output_dir = Path(job["output_dir"])
    minimum_free = float(
        job["config"].get("training", {}).get("minimum_free_gib", 1.0))
    free_gib = shutil.disk_usage(output_dir.parent).free / (1024 ** 3)
    if free_gib < minimum_free:
        raise OSError(
            f"Only {free_gib:.2f} GiB free; experiment requires at least "
            f"{minimum_free:.1f} GiB disk headroom")
    encoder_weights = job["config"]["model"].get("encoder_weights")
    if (encoder_weights == "imagenet" and not job.get("allow_weight_download")
            and not _cached_pretrained_weights(job["model_id"])):
        raise RuntimeError(
            "The requested ImageNet encoder weights are not found in the local cache. "
            "No download was attempted. Rerun with --allow-weight-download to explicitly "
            "permit the model library to fetch them, or set encoder_weights: null.")


def _run_child(job: dict[str, Any], store: QueueStore) -> int:
    command = [
        sys.executable, str(PROJECT_ROOT / "train_multilabel.py"),
        "--config", job["config_path"],
        "--model-id", job["model_id"],
        "--experiment-id", job["experiment_id"],
        "--output-dir", job["output_dir"],
        "--selection-manifest", job["selection_manifest"],
        "--control-file", job["control_file"],
        "--queue-position", str(job["queue_position"]),
        "--queue-total", str(job["queue_total"]),
    ]
    if job.get("checkpoint"):
        command.extend(["--resume", job["checkpoint"],
                        "--resume-mode", job["resume_mode"]])
    if job.get("additional_epochs") is not None:
        command.extend(["--additional-epochs", str(job["additional_epochs"])])
    if job.get("scheduler_policy"):
        command.extend(["--scheduler-policy", job["scheduler_policy"]])
    creationflags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                     if os.name == "nt" else 0)
    log_path = Path(job["output_dir"]) / "training.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            creationflags=creationflags,
        ) as process:
            store.update_job(
                job["experiment_id"], status="RUNNING", pid=process.pid,
                started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                attempts=int(job.get("attempts", 0)) + 1,
            )
            try:
                if process.stdout is not None:
                    for line in process.stdout:
                        print(line, end="")
                        log.write(line)
                return_code = process.wait()
            except KeyboardInterrupt:
                print("\nInterrupt requested; waiting for the current safe checkpoint boundary.")
                if os.name == "nt" and hasattr(signal, "CTRL_BREAK_EVENT"):
                    process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    process.send_signal(signal.SIGINT)
                try:
                    return_code = process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    return_code = process.wait(timeout=10)
                store.update_job(job["experiment_id"], status="INTERRUPTED",
                                 return_code=return_code)
                return return_code
    return return_code


def run_queue(queue_id: str, store: QueueStore | None = None) -> int:
    store = store or QueueStore()
    state = store.load()
    queue = next((item for item in state["queues"]
                  if item["queue_id"] == queue_id), None)
    if queue is None:
        raise KeyError(f"Unknown queue {queue_id!r}")
    failures = 0
    with ExperimentLock():
        for job in queue["jobs"]:
            if job["status"] in {"COMPLETED", "CANCELLED"}:
                continue
            if job["status"] == "RUNNING":
                raise RuntimeError(
                    f"Experiment {job['experiment_id']} is already marked RUNNING")
            try:
                _preflight_job(job)
                write_control_file(job["control_file"], "run")
                return_code = _run_child(job, store)
                status_file = Path(job["output_dir"]) / "training_status.json"
                if status_file.is_file():
                    training_state = json.loads(
                        status_file.read_text(encoding="utf-8")).get("state")
                else:
                    training_state = None
                if training_state == "COMPLETED" and return_code == 0:
                    final_state = "COMPLETED"
                elif training_state == "CANCELLED":
                    final_state = "CANCELLED"
                elif training_state == "INTERRUPTED" or return_code in {130, -2, 3221225786}:
                    final_state = "INTERRUPTED"
                else:
                    final_state = "FAILED"
                store.update_job(job["experiment_id"], status=final_state,
                                 return_code=return_code)
                if final_state not in {"COMPLETED", "CANCELLED"}:
                    failures += 1
            except (OSError, RuntimeError, ValueError, FileNotFoundError) as exc:
                print(f"Experiment {job['experiment_id']} failed preflight: {exc}")
                store.update_job(job["experiment_id"], status="FAILED",
                                 error=str(exc))
                failures += 1
            except KeyboardInterrupt:
                store.update_job(job["experiment_id"], status="INTERRUPTED")
                raise
    return 1 if failures else 0

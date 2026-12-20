"""Experiment discovery, validation comparisons, CSV/JSON reports, and plots."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT


def discover_experiments(root: str | Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    root = Path(root)
    records = []
    search_roots = (
        root / "outputs" / "pilot_runs",
        root / "outputs" / "experiments",
        root / "outputs" / "multilabel",
    )
    for base in search_roots:
        if not base.is_dir():
            continue
        for manifest in base.glob("**/experiment.json"):
            record = json.loads(manifest.read_text(encoding="utf-8"))
            record["_directory"] = str(manifest.parent)
            records.append(record)
    records.sort(key=lambda row: row.get("created_at", ""))
    return records


def find_experiment(experiment_id: str,
                    root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    matches = [
        row for row in discover_experiments(root)
        if row.get("experiment_id") == experiment_id
    ]
    if not matches:
        raise KeyError(f"No experiment record found for {experiment_id!r}")
    if len(matches) > 1:
        raise ValueError(f"Experiment ID {experiment_id!r} is not unique")
    return matches[0]


def _load_history(experiment: dict[str, Any]) -> list[dict[str, Any]]:
    directory = Path(experiment["_directory"])
    path = directory / "history.json"
    if not path.is_file():
        return []
    history = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(history, list):
        raise ValueError(f"Expected history array in {path}")
    return history


def _load_validation_report(experiment: dict[str, Any]) -> dict[str, Any] | None:
    directory = Path(experiment["_directory"])
    registered_path = experiment.get("latest_validation_report")
    path = Path(registered_path) if registered_path else (
        directory / "full_image_validation.json")
    if not path.is_absolute():
        path = directory / path
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("split") != "val":
        raise ValueError(f"Only validation reports are accepted for comparisons: {path}")
    return report


def experiment_summary(experiment: dict[str, Any]) -> dict[str, Any]:
    history = _load_history(experiment)
    validation = _load_validation_report(experiment)
    last = history[-1] if history else {}
    config = experiment.get("config", {})
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    directory = Path(experiment["_directory"])
    status_path = directory / "training_status.json"
    status = (json.loads(status_path.read_text(encoding="utf-8"))
              if status_path.is_file() else {})
    smoke_path = PROJECT_ROOT / "outputs" / "multilabel" / "smoke_test_report.json"
    smoke_models = {}
    if smoke_path.is_file():
        smoke_models = {
            row["model_id"]: row for row in
            json.loads(smoke_path.read_text(encoding="utf-8")).get("results", [])
        }
    per_class = (validation or {}).get("metrics", {}).get(
        "per_class", last.get("val_per_class", {}))
    result = {
        "experiment_id": experiment.get("experiment_id"),
        "parent_experiment": experiment.get("parent_experiment"),
        "model_id": experiment.get("model_id"),
        "architecture": experiment.get("architecture"),
        "status": experiment.get("status"),
        "epochs_completed": experiment.get("last_epoch", len(history)),
        "train_percent": data_cfg.get("train_percent", 100.0),
        "validation_percent": data_cfg.get("val_percent", 100.0),
        "batch_size": train_cfg.get("batch_size"),
        "gradient_accumulation_steps": train_cfg.get("gradient_accumulation_steps"),
        "tile_shape": data_cfg.get("tile_shape", [256, 256]),
        "train_loss": last.get("train_loss"),
        "validation_loss": last.get("val_loss"),
        "tile_validation_mean_defect_dice": last.get("val_mean_defect_dice"),
        "validation_kind": "full-image" if validation else "tile-level",
        "training_seconds": sum(row.get("epoch_seconds", 0) for row in history),
        "epoch_numbers": [row.get("epoch") for row in history],
        "training_loss_curve": [row.get("train_loss") for row in history],
        "tile_validation_loss_curve": [row.get("val_loss") for row in history],
        "parameters": experiment.get(
            "parameters",
            smoke_models.get(experiment.get("model_id"), {}).get("parameter_count")),
        "peak_allocated_vram_gib": status.get("peak_allocated_gib"),
        "peak_reserved_vram_gib": status.get("peak_reserved_gib"),
        "last_gpu_utilization_percent": status.get("gpu_utilization_percent"),
        "gpu_name": status.get("gpu_name"),
        "total_vram_gib": status.get("total_vram_gib"),
        "full_image_validation": validation is not None,
    }
    if validation:
        metrics = validation.get("metrics", {})
        result.update({
            "competition_style_dice": metrics.get("competition_style_dice"),
            "positive_mask_dice": metrics.get("positive_mask_dice"),
            "mean_defect_dice": metrics.get("mean_defect_dice"),
            "pooled_pixel_dice": metrics.get("pooled_pixel_dice"),
            "image_classification_macro_f1": metrics.get("image_classification_macro_f1"),
            "false_alarm_rate_on_normal_images": metrics.get(
                "false_alarm_rate_on_normal_images"),
            "missed_defect_rate": metrics.get("missed_defect_rate"),
            "mean_seconds_per_image": validation.get("mean_seconds_per_image"),
            "validation_image_ids": validation.get("image_ids", []),
        })
    else:
        result["mean_defect_dice"] = last.get("val_mean_defect_dice")
    for class_id in range(1, 5):
        name = f"class_{class_id}"
        item = per_class.get(name, {})
        result[f"{name}_dice"] = item.get("pooled_dice")
        result[f"{name}_iou"] = item.get("iou")
        result[f"{name}_precision"] = item.get("precision")
        result[f"{name}_recall"] = item.get("recall")
        if validation:
            metrics = validation.get("metrics", {})
            result[f"{name}_image_precision"] = metrics.get(
                "per_class_image_precision", {}).get(name)
            result[f"{name}_image_recall"] = metrics.get(
                "per_class_image_recall", {}).get(name)
            result[f"{name}_image_f1"] = metrics.get(
                "per_class_image_f1", {}).get(name)
    return result


def compare_experiments(experiment_ids: list[str],
                        root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    if len(experiment_ids) < 2:
        raise ValueError("Compare at least two completed or partially trained experiments")
    records = [find_experiment(identifier, root) for identifier in experiment_ids]
    summaries = [experiment_summary(record) for record in records]
    warnings = []
    train_budgets = {row["train_percent"] for row in summaries}
    val_budgets = {row["validation_percent"] for row in summaries}
    if len(train_budgets) > 1 or len(val_budgets) > 1:
        warnings.append(
            "Training/validation percentages differ; model scores are not a controlled "
            "architecture-only comparison.")
    if len({tuple(row["tile_shape"]) for row in summaries}) > 1:
        warnings.append("Tile dimensions differ; throughput and scores may not be comparable.")
    for record in records:
        manifest_path = Path(record.get("selection_manifest", ""))
        if not manifest_path.is_absolute():
            manifest_path = Path(record["_directory"]) / manifest_path
        if manifest_path.is_file():
            selection = json.loads(manifest_path.read_text(encoding="utf-8"))
            record["_train_subset_hash"] = selection["train"].get("image_ids_sha256")
            record["_val_subset_hash"] = selection["validation"].get("image_ids_sha256")
        else:
            record["_train_subset_hash"] = None
            record["_val_subset_hash"] = None
    if len({record.get("_train_subset_hash") for record in records}) > 1:
        warnings.append(
            "Training image subsets differ; comparisons reflect different data budgets.")
    if len({record.get("_val_subset_hash") for record in records}) > 1:
        warnings.append(
            "Validation image IDs differ; direct metric comparisons are not fully paired.")
    ids_by_experiment = [
        tuple(row.get("validation_image_ids", [])) for row in summaries
        if row.get("full_image_validation")
    ]
    if ids_by_experiment and len(set(ids_by_experiment)) > 1:
        warnings.append(
            "Full-image validation reports use different image identifiers.")
    return {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "experiment_ids": experiment_ids,
        "results": summaries,
        "warnings": warnings,
        "test_split_used": False,
    }


def write_comparison_report(report: dict[str, Any],
                            output_dir: str | Path | None = None) -> Path:
    destination = (Path(output_dir) if output_dir else
                   PROJECT_ROOT / "outputs" / "comparisons" /
                   datetime.now().strftime("comparison_%Y%m%d_%H%M%S"))
    destination.mkdir(parents=True, exist_ok=False)
    json_path = destination / "comparison.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = report["results"]
    non_tabular = {
        "validation_image_ids", "epoch_numbers",
        "training_loss_curve", "tile_validation_loss_curve",
    }
    fields = list(dict.fromkeys(key for row in rows for key in row
                                if key not in non_tabular))
    with (destination / "comparison.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items()
                          if key in fields} for row in rows)
    _write_metric_plot(rows, destination / "comparison.png")
    return json_path


def _write_metric_plot(rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate comparison visualizations") from exc
    labels = [str(row["experiment_id"]) for row in rows]
    figure, axes = plt.subplots(1, 3, figsize=(max(15, len(labels) * 3), 4))
    axis = axes[0]
    scores = [row.get("mean_defect_dice") for row in rows]
    usable = [(label, score) for label, score in zip(labels, scores)
              if score is not None]
    if usable:
        axis.bar([item[0] for item in usable], [float(item[1]) for item in usable])
        axis.set_ylim(0, 1)
        axis.set_ylabel("Mean defect Dice")
        axis.tick_params(axis="x", rotation=30)
    else:
        axis.text(0.5, 0.5, "No validation scores recorded",
                  ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
    axis.set_title("Validation score")
    curve_axis = axes[1]
    for row in rows:
        if row.get("epoch_numbers"):
            label = str(row["experiment_id"])
            curve_axis.plot(
                row["epoch_numbers"], row["training_loss_curve"],
                linestyle="--", label=f"{label} train")
            curve_axis.plot(
                row["epoch_numbers"], row["tile_validation_loss_curve"],
                label=f"{label} tile val")
    curve_axis.set_title("Training / tile-validation loss")
    curve_axis.set_xlabel("Epoch")
    curve_axis.set_ylabel("Loss")
    if curve_axis.lines:
        curve_axis.legend(fontsize=7)
    memory_axis = axes[2]
    memory = [row.get("peak_allocated_vram_gib") for row in rows]
    memory_rows = [(label, value) for label, value in zip(labels, memory)
                   if value is not None]
    if memory_rows:
        memory_axis.bar([item[0] for item in memory_rows],
                        [float(item[1]) for item in memory_rows])
        memory_axis.set_ylabel("Peak allocated VRAM (GiB)")
        memory_axis.tick_params(axis="x", rotation=30)
    else:
        memory_axis.text(0.5, 0.5, "No GPU training measurements recorded",
                         ha="center", va="center",
                         transform=memory_axis.transAxes)
        memory_axis.set_axis_off()
    memory_axis.set_title("Hardware profile")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def probability_storage_estimate(
    image_count: int, image_shape: tuple[int, int] = (256, 1600),
    channels: int = 4, bytes_per_value: int = 2,
) -> dict[str, Any]:
    if min(image_count, *image_shape, channels, bytes_per_value) <= 0:
        raise ValueError("Image count, dimensions, channels, and precision must be positive")
    size = image_count * image_shape[0] * image_shape[1] * channels * bytes_per_value
    return {"bytes_uncompressed": size, "gib_uncompressed": size / (1024 ** 3)}

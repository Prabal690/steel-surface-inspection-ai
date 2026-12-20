"""Validated experiment configuration resolution."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path
from typing import Any

import yaml

from src.config import PROJECT_ROOT
from src.models import MODEL_REGISTRY

MODEL_CONFIGS = {
    "M01": "experiments/configs/M01_unetpp_resnet34.yaml",
    "M02": "experiments/configs/M02_unet_efficientnet_b0.yaml",
    "M03": "experiments/configs/M03_fpn_efficientnet_b0.yaml",
    "M04": "experiments/configs/M04_deeplabv3plus_resnet18.yaml",
}

OPTIMIZERS = ("AdamW", "Adam", "SGD")
LOSSES = ("bce_dice", "bce", "dice", "focal", "tversky", "focal_tversky")
AUGMENTATION_LEVELS = ("none", "weak", "medium", "strong")


def parse_tile_shape(value: Any) -> tuple[int, int]:
    """Parse square or rectangular tile dimensions as (height, width)."""
    if isinstance(value, int):
        shape = (value, value)
    elif isinstance(value, str):
        parts = re.split(r"[xX,]", value.strip())
        if len(parts) == 1:
            parts *= 2
        if len(parts) != 2:
            raise ValueError("Tile size must be N or HEIGHTxWIDTH, e.g. 256x512")
        try:
            shape = (int(parts[0]), int(parts[1]))
        except ValueError as exc:
            raise ValueError("Tile dimensions must be integers") from exc
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        if any(isinstance(item, float)
               and (not math.isfinite(item) or not item.is_integer())
               for item in value):
            raise ValueError("Tile dimensions must be integers")
        shape = (int(value[0]), int(value[1]))
    else:
        raise ValueError("Tile size must be N or a two-value HEIGHTxWIDTH shape")
    height, width = shape
    if height <= 0 or width <= 0:
        raise ValueError("Tile dimensions must be positive")
    if height % 32 or width % 32:
        raise ValueError("Both tile dimensions must be divisible by 32 for the registered encoders")
    return shape


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return value


def _positive_int(name: str, value: Any, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, float) and (
            not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    minimum = 0 if allow_zero else 1
    if result < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def validate_experiment_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize values used by the four-channel trainer."""
    model_cfg = config.setdefault("model", {})
    data_cfg = config.setdefault("data", {})
    train_cfg = config.setdefault("training", {})
    model_id = str(model_cfg.get("id", "")).upper()
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {model_id!r}; choose from {sorted(MODEL_REGISTRY)}")
    model_cfg["id"] = model_id

    epochs = _positive_int("epochs", train_cfg.get("epochs", 40))
    batch_size = _positive_int("batch_size", train_cfg.get("batch_size", 4))
    accumulation = _positive_int(
        "gradient_accumulation_steps", train_cfg.get("gradient_accumulation_steps", 1))
    workers = _positive_int("num_workers", data_cfg.get("num_workers", 0), allow_zero=True)
    seed = _positive_int("seed", train_cfg.get("seed", 42), allow_zero=True)
    freeze_epochs = _positive_int(
        "freeze_encoder_epochs", train_cfg.get("freeze_encoder_epochs", 0),
        allow_zero=True)
    if freeze_epochs > epochs:
        raise ValueError("freeze_encoder_epochs cannot exceed the experiment's epoch count")
    patience = _positive_int(
        "early_stopping_patience", train_cfg.get("early_stopping_patience", 8),
        allow_zero=True)
    validation_every = _positive_int(
        "val_every", train_cfg.get("val_every", 1))

    lr = float(train_cfg.get("lr", 3e-4))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be a finite positive number")
    train_cfg["lr"] = lr
    optimizer = str(train_cfg.get("optimizer", "AdamW"))
    if optimizer.lower() not in {name.lower() for name in OPTIMIZERS}:
        raise ValueError(f"Unsupported optimizer {optimizer!r}; choose from {OPTIMIZERS}")
    train_cfg["optimizer"] = next(
        name for name in OPTIMIZERS if name.lower() == optimizer.lower())
    loss_name = str(train_cfg.get("loss", "bce_dice")).lower().replace("-", "_")
    if loss_name not in LOSSES:
        raise ValueError(f"Unsupported loss {loss_name!r}; choose from {LOSSES}")
    train_cfg["loss"] = loss_name

    train_percent = float(data_cfg.get("train_percent", 100.0))
    val_percent = float(data_cfg.get("val_percent", 100.0))
    for name, value in (("train_percent", train_percent), ("val_percent", val_percent)):
        if not math.isfinite(value) or not 0 < value <= 100:
            raise ValueError(f"{name} must be greater than 0 and at most 100")
    data_cfg["train_percent"] = train_percent
    data_cfg["val_percent"] = val_percent
    validation_subset_percent = float(
        train_cfg.get("validation_subset_percent", 100.0))
    if (not math.isfinite(validation_subset_percent)
            or not 0 < validation_subset_percent <= 100):
        raise ValueError(
            "validation_subset_percent must be greater than 0 and at most 100")
    empty_fraction = float(train_cfg.get("empty_fraction", 0.15))
    if not math.isfinite(empty_fraction) or not 0 <= empty_fraction <= 1:
        raise ValueError("empty_fraction must be between 0 and 1")
    train_cfg["validation_subset_percent"] = validation_subset_percent
    train_cfg["empty_fraction"] = empty_fraction
    train_cfg["val_every"] = validation_every
    data_cfg["num_workers"] = workers
    data_cfg["tile_shape"] = list(parse_tile_shape(
        data_cfg.get("tile_shape", data_cfg.get("tile_size", 256))))
    data_cfg["tile_size"] = (
        data_cfg["tile_shape"][0]
        if data_cfg["tile_shape"][0] == data_cfg["tile_shape"][1]
        else list(data_cfg["tile_shape"]))
    data_cfg["image_shape"] = list(parse_tile_shape_for_image(
        data_cfg.get("image_shape", (256, 1600))))

    inference_cfg = config.setdefault("inference", {})
    if "stride" not in inference_cfg:
        inference_cfg["stride"] = [
            max(1, int(data_cfg["tile_shape"][0] * 0.75)),
            max(1, int(data_cfg["tile_shape"][1] * 0.75)),
        ]
    else:
        stride = inference_cfg["stride"]
        if isinstance(stride, int):
            stride = (stride, stride)
        elif isinstance(stride, (list, tuple)) and len(stride) == 2:
            stride = (int(stride[0]), int(stride[1]))
        else:
            raise ValueError("inference.stride must be a positive integer or [height, width]")
        if any(value <= 0 for value in stride):
            raise ValueError("Inference stride values must be positive")
        inference_cfg["stride"] = list(stride)

    train_cfg["epochs"] = epochs
    train_cfg["batch_size"] = batch_size
    train_cfg["gradient_accumulation_steps"] = accumulation
    train_cfg["seed"] = seed
    train_cfg["freeze_encoder_epochs"] = freeze_epochs
    train_cfg["early_stopping_patience"] = patience
    train_cfg["early_stopping"] = bool(train_cfg.get("early_stopping", True))
    if not train_cfg["early_stopping"]:
        train_cfg["early_stopping_patience"] = 0
    augmentation = train_cfg.get("augmentation", "medium")
    if augmentation is False:
        augmentation = "none"
    elif augmentation is True:
        augmentation = "medium"
    train_cfg["augmentation"] = str(augmentation).lower()
    if train_cfg["augmentation"] not in AUGMENTATION_LEVELS:
        raise ValueError(
            f"Unsupported augmentation level {train_cfg['augmentation']!r}; "
            f"choose from {AUGMENTATION_LEVELS}")
    train_cfg["amp"] = bool(train_cfg.get("amp", True))
    train_cfg["rare_sampling"] = bool(train_cfg.get("rare_sampling", True))
    train_cfg["channels_last"] = bool(train_cfg.get("channels_last", True))
    train_cfg["pin_memory"] = bool(train_cfg.get("pin_memory", True))
    train_cfg["persistent_workers"] = bool(
        train_cfg.get("persistent_workers", workers > 0)) and workers > 0
    train_cfg["weight_decay"] = float(train_cfg.get("weight_decay", 1e-4))
    if not math.isfinite(train_cfg["weight_decay"]) or train_cfg["weight_decay"] < 0:
        raise ValueError("weight_decay must be a finite non-negative number")
    train_cfg["prefetch_factor"] = _positive_int(
        "prefetch_factor", train_cfg.get("prefetch_factor", 2))
    train_cfg["momentum"] = float(train_cfg.get("momentum", 0.9))
    if not 0 <= train_cfg["momentum"] <= 1:
        raise ValueError("SGD momentum must be between 0 and 1")
    train_cfg["minimum_free_gib"] = float(train_cfg.get("minimum_free_gib", 1.0))
    if not math.isfinite(train_cfg["minimum_free_gib"]) or train_cfg["minimum_free_gib"] < 0:
        raise ValueError("minimum_free_gib must be a finite non-negative number")
    model_cfg["gradient_checkpointing"] = bool(
        model_cfg.get("gradient_checkpointing", True))
    data_cfg["use_clahe"] = bool(data_cfg.get("use_clahe", True))
    return config


def resolve_experiment_config(
    model_id: str,
    overrides: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a model's existing YAML recipe and apply validated CLI overrides."""
    overrides = dict(overrides or {})
    model_id = str(model_id).upper()
    if model_id not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model {model_id!r}; choose from {sorted(MODEL_CONFIGS)}")
    path = Path(config_path) if config_path else PROJECT_ROOT / MODEL_CONFIGS[model_id]
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    config = copy.deepcopy(_read_yaml(path))
    config.setdefault("model", {})["id"] = model_id
    config.setdefault("data", {})
    config.setdefault("training", {})
    tile_shape_overridden = (
        overrides.get("tile_shape") is not None
        or overrides.get("tile_height") is not None
        or overrides.get("tile_width") is not None
    )

    mapping = {
        "epochs": ("training", "epochs"),
        "batch_size": ("training", "batch_size"),
        "gradient_accumulation_steps": ("training", "gradient_accumulation_steps"),
        "workers": ("data", "num_workers"),
        "lr": ("training", "lr"),
        "optimizer": ("training", "optimizer"),
        "loss": ("training", "loss"),
        "train_percent": ("data", "train_percent"),
        "val_percent": ("data", "val_percent"),
        "tile_shape": ("data", "tile_shape"),
        "seed": ("training", "seed"),
        "amp": ("training", "amp"),
        "gradient_checkpointing": ("model", "gradient_checkpointing"),
        "freeze_encoder_epochs": ("training", "freeze_encoder_epochs"),
        "early_stopping": ("training", "early_stopping"),
        "patience": ("training", "early_stopping_patience"),
        "augmentation": ("training", "augmentation"),
        "rare_sampling": ("training", "rare_sampling"),
        "clahe": ("data", "use_clahe"),
        "channels_last": ("training", "channels_last"),
        "pin_memory": ("training", "pin_memory"),
        "persistent_workers": ("training", "persistent_workers"),
        "prefetch_factor": ("training", "prefetch_factor"),
        "empty_fraction": ("training", "empty_fraction"),
        "val_every": ("training", "val_every"),
        "train_val_percent": ("training", "validation_subset_percent"),
        "hard_negative_weights": ("training", "hard_negative_weights"),
        "weight_decay": ("training", "weight_decay"),
        "momentum": ("training", "momentum"),
        "cudnn_benchmark": ("training", "cudnn_benchmark"),
        "name": ("experiment", "name"),
    }
    aliases = {
        "learning_rate": "lr",
        "num_workers": "workers",
        "early_stopping_patience": "patience",
        "gradient_accumulation": "gradient_accumulation_steps",
        "validation_every": "val_every",
        "validation_subset_percent": "train_val_percent",
    }
    for alias, canonical in aliases.items():
        if alias in overrides and canonical not in overrides:
            overrides[canonical] = overrides[alias]
    for override_name, (section, key) in mapping.items():
        if override_name in overrides and overrides[override_name] is not None:
            config.setdefault(section, {})[key] = overrides[override_name]
    if overrides.get("pilot"):
        config["training"]["pilot"] = True
    if overrides.get("tile_height") is not None or overrides.get("tile_width") is not None:
        old_h, old_w = parse_tile_shape(config["data"].get("tile_shape",
                                                            config["data"].get("tile_size", 256)))
        config["data"]["tile_shape"] = [
            int(overrides.get("tile_height", old_h)),
            int(overrides.get("tile_width", old_w)),
        ]
    if overrides.get("augmentation") == "none":
        config["training"]["augmentation"] = "none"
    if overrides.get("workers") is not None:
        config["data"]["num_workers"] = overrides["workers"]
    if tile_shape_overridden:
        tile_shape = parse_tile_shape(config["data"].get(
            "tile_shape", config["data"].get("tile_size", 256)))
        config.setdefault("inference", {})["stride"] = [
            max(1, int(tile_shape[0] * 0.75)),
            max(1, int(tile_shape[1] * 0.75)),
        ]
    config.setdefault("experiment", {})
    if overrides.get("name"):
        config["experiment"]["name"] = str(overrides["name"])
    return validate_experiment_config(config)


def config_yaml(config: dict[str, Any]) -> str:
    """Serialize a resolved config without sorting the established sections."""
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=False)


def parse_tile_shape_for_image(value: Any) -> tuple[int, int]:
    """Parse image dimensions; unlike model tiles, dimensions need not align to 32."""
    if isinstance(value, str):
        parts = re.split(r"[xX,]", value.strip())
        if len(parts) != 2:
            raise ValueError("image_shape must be HEIGHTxWIDTH")
        value = (int(parts[0]), int(parts[1]))
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("image_shape must contain height and width")
    shape = (int(value[0]), int(value[1]))
    if min(shape) <= 0:
        raise ValueError("image_shape values must be positive")
    return shape

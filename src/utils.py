"""Small shared helpers: seeding, device, checkpoint save/load."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch installed via requirements
        pass


def get_device(preferred: str = "cuda") -> str:
    import torch
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    if preferred == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def save_checkpoint(path, model, optimizer=None, epoch: int = 0,
                    metrics: dict | None = None, config: dict | None = None,
                    extra: dict | None = None) -> Path:
    """Save everything needed to rebuild + audit the model later.

    ``config`` is stored inside the checkpoint on purpose: inference must use
    exactly the preprocessing the checkpoint was trained with (CLAHE, tile
    size, encoder, ...) - see the 'Freeze + audit' step in the deck.
    """
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
        "config": config or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path) -> dict:
    import torch
    # weights_only=False: our own checkpoint (contains config dicts).
    return torch.load(str(path), map_location="cpu", weights_only=False)


def load_thresholds_file(path) -> dict[int, float]:
    """Load per-class thresholds written by calibrate_thresholds.py.

    JSON keys are strings; returns ``{class_id: threshold}`` with int keys,
    ready for ``SteelSegmenter.predict_array(threshold=...)``.
    """
    import json
    data = json.loads(Path(path).read_text())
    thresholds = data.get("thresholds", data)  # tolerate a bare {class: thr} file
    return {int(k): float(v) for k, v in thresholds.items()}


def build_model_from_checkpoint(ckpt: dict, device: str = "cpu"):
    """Rebuild the exact model architecture recorded in a checkpoint."""
    from src.models import build_model

    cfg = ckpt.get("config", {}) or {}
    model_cfg = cfg.get("model", {})
    model = build_model(
        encoder=model_cfg.get("encoder", "resnet34"),
        encoder_weights=None,  # weights come from the checkpoint, not ImageNet
        in_channels=model_cfg.get("in_channels", 3),
        num_classes=model_cfg.get("num_classes", 5),
        deep_supervision=model_cfg.get("deep_supervision", False),
        use_aspp=model_cfg.get("use_aspp", False),
        gradient_checkpointing=model_cfg.get("gradient_checkpointing", False),
    )
    state = ckpt.get("model_state", ckpt)
    missing_unexpected = model.load_state_dict(state, strict=False)
    if missing_unexpected.missing_keys or missing_unexpected.unexpected_keys:
        print("Checkpoint load warnings:",
              "missing:", missing_unexpected.missing_keys,
              "unexpected:", missing_unexpected.unexpected_keys)
    import torch
    return model.to(device).eval(), cfg

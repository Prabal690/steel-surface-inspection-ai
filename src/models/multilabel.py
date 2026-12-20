"""Four independent sigmoid segmentation architectures (neutral class IDs)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.models.checkpointing import checkpoint_context
from src.models.unetpp import UNetPP

MODEL_REGISTRY = {
    "M01": {
        "name": "U-Net++",
        "encoder": "resnet34",
        "implementation": "preserved project U-Net++",
    },
    "M02": {
        "name": "U-Net",
        "encoder": "timm-efficientnet-b0",
        "implementation": "segmentation-models-pytorch",
    },
    "M03": {
        "name": "Feature Pyramid Network",
        "encoder": "timm-efficientnet-b0",
        "implementation": "segmentation-models-pytorch",
    },
    "M04": {
        "name": "DeepLabV3+",
        "encoder": "resnet18",
        "implementation": "segmentation-models-pytorch",
    },
}

NUM_DEFECT_CHANNELS = 4


class CheckpointedSegmentationModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return checkpoint(
                self.model, images, use_reentrant=False,
                context_fn=lambda: checkpoint_context(self.model))
        return self.model(images)


def build_multilabel_model(model_id: str, encoder_weights: str | None = "imagenet",
                           gradient_checkpointing: bool = True) -> nn.Module:
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model ID {model_id!r}; choose from {sorted(MODEL_REGISTRY)}")

    if model_id == "M01":
        return UNetPP(
            encoder="resnet34", encoder_weights=encoder_weights,
            in_channels=3, num_classes=NUM_DEFECT_CHANNELS,
            gradient_checkpointing=gradient_checkpointing,
        )

    import segmentation_models_pytorch as smp

    spec = MODEL_REGISTRY[model_id]
    constructor = {
        "M02": smp.Unet,
        "M03": smp.FPN,
        "M04": smp.DeepLabV3Plus,
    }[model_id]
    model = constructor(
        encoder_name=spec["encoder"],
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=NUM_DEFECT_CHANNELS,
        activation=None,
    )
    return CheckpointedSegmentationModel(model) if gradient_checkpointing else model

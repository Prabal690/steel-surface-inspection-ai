"""Model factory."""

from src.models.unetpp import (ASPPBottleneck, ConvBlock, ResNet34Encoder,
                               ScratchEncoder, UNetPP)
from src.models.multilabel import MODEL_REGISTRY, build_multilabel_model

__all__ = ["UNetPP", "ConvBlock", "ResNet34Encoder", "ScratchEncoder",
           "ASPPBottleneck", "build_model", "MODEL_REGISTRY",
           "build_multilabel_model"]


def build_model(encoder: str = "resnet34", encoder_weights: str | None = "imagenet",
                in_channels: int = 3, num_classes: int = 5,
                deep_supervision: bool = False,
                use_aspp: bool = False,
                gradient_checkpointing: bool = False) -> UNetPP:
    return UNetPP(in_channels=in_channels, num_classes=num_classes,
                  encoder=encoder, encoder_weights=encoder_weights,
                  deep_supervision=deep_supervision, use_aspp=use_aspp,
                  gradient_checkpointing=gradient_checkpointing)

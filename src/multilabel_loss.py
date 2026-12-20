"""Common BCE-with-logits plus soft Dice loss for independent defect masks."""

from __future__ import annotations

import torch
import torch.nn as nn


class BCEWithDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0,
                 smooth: float = 1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape or logits.ndim != 4:
            raise ValueError(
                f"Expected matching [batch, 4, height, width] tensors; "
                f"got logits={tuple(logits.shape)}, target={tuple(target.shape)}")
        bce = self.bce(logits, target)
        probabilities = torch.sigmoid(logits.float())
        target = target.float()
        dims = (0, 2, 3)
        intersection = (probabilities * target).sum(dims)
        denominator = probabilities.sum(dims) + target.sum(dims)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce_weight * bce + self.dice_weight * (1.0 - dice.mean())


class MultiLabelSegmentationLoss(nn.Module):
    """Loss recipes for four independent binary defect channels."""

    def __init__(self, mode: str = "bce_dice", bce_weight: float = 1.0,
                 dice_weight: float = 1.0, smooth: float = 1e-6,
                 focal_gamma: float = 2.0, tversky_alpha: float = 0.3,
                 tversky_beta: float = 0.7):
        super().__init__()
        self.mode = mode
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape or logits.ndim != 4:
            raise ValueError(
                f"Expected matching [batch, 4, height, width] tensors; "
                f"got logits={tuple(logits.shape)}, target={tuple(target.shape)}")
        logits = logits.float()
        target = target.float()
        probabilities = torch.sigmoid(logits)
        dims = (0, 2, 3)
        intersection = (probabilities * target).sum(dims)
        denominator = probabilities.sum(dims) + target.sum(dims)
        dice_loss = 1.0 - ((2 * intersection + self.smooth)
                           / (denominator + self.smooth)).mean()
        bce_loss = self.bce(logits, target)
        if self.mode == "bce":
            return bce_loss
        if self.mode == "dice":
            return dice_loss
        if self.mode == "bce_dice":
            return self.bce_weight * bce_loss + self.dice_weight * dice_loss

        bce_per_pixel = nn.functional.binary_cross_entropy_with_logits(
            logits, target, reduction="none")
        pt = torch.exp(-bce_per_pixel)
        focal_loss = (((1.0 - pt) ** self.focal_gamma) * bce_per_pixel).mean()
        tp = (probabilities * target).sum(dims)
        fp = (probabilities * (1.0 - target)).sum(dims)
        fn = ((1.0 - probabilities) * target).sum(dims)
        tversky = (tp + self.smooth) / (
            tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.smooth)
        tversky_loss = 1.0 - tversky.mean()
        if self.mode == "focal":
            return focal_loss
        if self.mode == "tversky":
            return tversky_loss
        if self.mode == "focal_tversky":
            return focal_loss + tversky_loss
        raise ValueError(f"Unknown multi-label loss mode {self.mode!r}")


def build_multilabel_loss(mode: str = "bce_dice", **kwargs) -> nn.Module:
    """Build one supported multi-label loss recipe."""
    supported = {"bce_dice", "bce", "dice", "focal", "tversky", "focal_tversky"}
    if mode not in supported:
        raise ValueError(f"Unknown loss {mode!r}; choose from {sorted(supported)}")
    return MultiLabelSegmentationLoss(mode=mode, **kwargs)

"""Segmentation losses: Dice / Focal / Tversky (+ weighted cross-entropy).

The deck calls out Focal + Tversky for the severe background/defect imbalance
(~97.8% background pixels in validation). ``CombinedSegmentationLoss`` lets an
experiment pick the recipe with one string:

    dice_ce        - weighted CE + Dice          (baseline)
    focal_tversky  - Focal + Tversky + Dice      (rare-class aware)
    combined       - weighted CE + Focal + Tversky + Dice
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.constants import DEFECT_CLASS_IDS


def _one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6, include_background: bool = False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        one_hot = _one_hot(target, logits.shape[1])
        dims = (0, 2, 3)
        intersection = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice_per_class = (2 * intersection + self.smooth) / (denom + self.smooth)
        if not self.include_background and logits.shape[1] > 1:
            dice_per_class = dice_per_class[1:]
        return 1.0 - dice_per_class.mean()


class TverskyLoss(nn.Module):
    """Tversky index loss; beta > alpha penalises false negatives (missed defects)."""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6,
                 include_background: bool = False):
        super().__init__()
        self.alpha, self.beta, self.smooth = alpha, beta, smooth
        self.include_background = include_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        one_hot = _one_hot(target, logits.shape[1])
        dims = (0, 2, 3)
        tp = (probs * one_hot).sum(dims)
        fp = (probs * (1 - one_hot)).sum(dims)
        fn = ((1 - probs) * one_hot).sum(dims)
        index = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        if not self.include_background and logits.shape[1] > 1:
            index = index[1:]
        return 1.0 - index.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, target, weight=self.class_weights, reduction="none")
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()


class CombinedSegmentationLoss(nn.Module):
    def __init__(self, mode: str = "combined",
                 class_weights: list[float] | None = None,
                 num_classes: int = 5):
        super().__init__()
        self.mode = mode
        weights = None
        if class_weights is not None:
            weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", weights if weights is not None
                             else torch.ones(num_classes))
        self.ce = nn.CrossEntropyLoss(weight=self.class_weights)
        self.dice = DiceLoss(include_background=False)
        self.focal = FocalLoss(class_weights=self.class_weights)
        self.tversky = TverskyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.mode == "dice_ce":
            return self.ce(logits, target) + self.dice(logits, target)
        if self.mode == "focal_tversky":
            return self.focal(logits, target) + self.tversky(logits, target) \
                + 0.5 * self.dice(logits, target)
        # combined (default)
        return (self.ce(logits, target) + self.focal(logits, target)
                + self.tversky(logits, target) + self.dice(logits, target))


def default_class_weights() -> list[float]:
    """Down-weight background so defect pixels are not swamped (~97.8% bg)."""
    return [0.2, 1.0, 1.5, 2.0, 2.5]  # bg, scratch, scale, roll_mark, edge_crack


def build_loss(mode: str, class_weights: list[float] | None = None) -> CombinedSegmentationLoss:
    return CombinedSegmentationLoss(
        mode=mode, class_weights=class_weights or default_class_weights())

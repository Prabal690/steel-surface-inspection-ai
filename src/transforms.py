"""Preprocessing (CLAHE) + augmentation.

IMPORTANT (deck: 'Freeze + audit'): the *same* preprocessing must be used at
training and at inference for a given checkpoint. CLAHE is therefore applied
deterministically in the Dataset / inference pipeline (controlled by
``use_clahe`` in the config stored inside the checkpoint), NOT randomly here.
Random augmentation below is training-only.
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    import albumentations as A
    try:
        _Affine = A.Affine
    except AttributeError:  # older albumentations
        _Affine = A.ShiftScaleRotate
except ImportError:  # pragma: no cover
    A = None


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0,
                tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation, per channel.

    Steel-strip frames are effectively grayscale; applying CLAHE per channel
    keeps grayscale and 3-channel replicated inputs consistent.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if image.ndim == 2:
        return clahe.apply(image)
    return np.stack([clahe.apply(image[..., c]) for c in range(image.shape[2])], axis=2)


def get_train_transforms(strength: str = "medium", rectangular: bool = False):
    """Albumentations pipeline applied jointly to image + mask (uint8)."""
    if A is None:
        return None
    if strength not in {"weak", "medium", "strong"}:
        raise ValueError(f"Unknown augmentation strength: {strength!r}")
    transforms = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)]
    if strength in {"medium", "strong"}:
        transforms += [
            _Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1),
                    rotate=(-15, 15), p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.3),
        ]
    if strength == "strong":
        if not rectangular:
            transforms.append(A.RandomRotate90(p=0.3))
        transforms.append(A.CoarseDropout(
            num_holes_range=(1, 4), hole_height_range=(8, 32),
            hole_width_range=(8, 32), p=0.2))
    return A.Compose(transforms)


def get_val_transforms():
    """No augmentation on validation - metrics must stay comparable."""
    return None

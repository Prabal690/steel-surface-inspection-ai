"""Tile dataset + rare-defect-aware sampling weights.

Expects the outputs of ``prepare_data.py``:
    data/processed/masks/<image_id>.png     uint8, values 0..4
    data/processed/tiles.csv                image_id, split, x, y, ...
    data/raw/images/<image_id>.jpg          original steel-strip images

Each sample is one ``tile_size x tile_size`` crop (CLAHE -> augmentation ->
tensor). Full-image (overlap) evaluation lives in validate.py / inference.py.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.constants import DEFECT_TILE_BOOST, RARE_CLASS_BOOST
from src.tiling import extract_tile
from src.transforms import apply_clahe, get_train_transforms


@lru_cache(maxsize=16)
def read_grayscale(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


@lru_cache(maxsize=16)
def read_mask(path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return mask.astype(np.uint8)


@lru_cache(maxsize=16)
def read_grayscale_clahe(path) -> np.ndarray:
    return apply_clahe(read_grayscale(path))


def image_to_3ch(image: np.ndarray) -> np.ndarray:
    """Grayscale (h,w) -> (h,w,3) so ImageNet-style encoders can be used."""
    if image.ndim == 2:
        return np.stack([image] * 3, axis=2)
    if image.shape[2] == 1:
        return np.concatenate([image] * 3, axis=2)
    return image


class SteelTileDataset(Dataset):
    def __init__(self, tiles_csv, img_dir, mask_dir, split: str = "train",
                 tile_size: int = 256, use_clahe: bool = True,
                 augment: bool = False, aug_strength: str = "medium"):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.tile_size = tile_size
        self.use_clahe = use_clahe
        self.augment = augment
        self.transform = get_train_transforms(aug_strength) if augment else None

        df = pd.read_csv(tiles_csv)
        if "split" in df.columns:
            df = df[df["split"] == split]
        self.rows = df.reset_index(drop=True)
        if len(self.rows) == 0:
            raise ValueError(
                f"No tiles for split='{split}' in {tiles_csv}. "
                "Run prepare_data.py first, or check the split column.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        image_id = str(row["image_id"])
        y, x = int(row["y"]), int(row["x"])

        image_path = self.img_dir / image_id
        image = (read_grayscale_clahe(image_path) if self.use_clahe
                 else read_grayscale(image_path))
        mask = read_mask(self.mask_dir / f"{Path(image_id).stem}.png")

        # Match inference: CLAHE is applied to the full image before tiling.
        image = extract_tile(image, y, x, self.tile_size, pad_value=0).copy()
        mask = extract_tile(mask, y, x, self.tile_size, pad_value=0).copy()

        # Training-only augmentation runs after deterministic preprocessing.
        image = image_to_3ch(image)

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]

        image_t = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return image_t, mask_t


def compute_tile_weights(tiles_csv, mask_dir, split: str = "train",
                         tile_size: int = 256,
                         rare_boost: dict | None = None,
                         defect_boost: float = DEFECT_TILE_BOOST) -> np.ndarray:
    """Per-tile sampling weight for WeightedRandomSampler.

    Weight grows with (a) whether the tile contains any defect at all and
    (b) how rare the rarest defect class in the tile is. This is the
    'rare-defect-aware tile sampling' from the deck - background-only tiles
    are sampled far less often so the ~97.8% background pixels cannot drown
    out rare classes such as edge cracks.
    """
    rare_boost = rare_boost or RARE_CLASS_BOOST
    df = pd.read_csv(tiles_csv)
    if "split" in df.columns:
        df = df[df["split"] == split]
    df = df.reset_index(drop=True)

    weights = np.ones(len(df), dtype=np.float64)
    if "present_classes" in df.columns and "defect_pixels" in df.columns:
        for idx, row in df.iterrows():
            classes = row["present_classes"]
            if pd.isna(classes) or not str(classes).strip():
                continue
            present = [int(c) for c in str(classes).split("+") if c]
            if present:
                rarest_boost = max(float(rare_boost.get(c, 1.0)) for c in present)
                defect_fraction = float(row["defect_pixels"]) / (tile_size * tile_size)
                weights[idx] = defect_boost * rarest_boost * (0.5 + defect_fraction)
        return weights

    mask_dir = Path(mask_dir)
    # Group by image so each mask is loaded once, then discarded.
    for image_id, group in df.groupby("image_id"):
        mask_path = mask_dir / f"{Path(str(image_id)).stem}.png"
        if not mask_path.exists():
            continue
        mask = read_mask(mask_path)
        for idx, row in group.iterrows():
            tile = extract_tile(mask, int(row["y"]), int(row["x"]), tile_size)
            present = [int(c) for c in np.unique(tile) if c != 0]
            if present:
                rarest_boost = max(float(rare_boost.get(c, 1.0)) for c in present)
                defect_fraction = float(np.mean(tile > 0))
                weights[idx] = defect_boost * rarest_boost * (0.5 + defect_fraction)
    return weights

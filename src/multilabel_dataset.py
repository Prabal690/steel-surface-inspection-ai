"""Tile dataset for independent four-channel binary segmentation targets."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.constants import DEFECT_CLASS_IDS
from src.dataset import image_to_3ch, read_grayscale, read_grayscale_clahe
from src.tiling import extract_rect_tile
from src.transforms import get_train_transforms


@lru_cache(maxsize=16)
def read_multilabel_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Could not read multi-label mask: {path}")
    if mask.ndim != 3 or mask.shape[2] != len(DEFECT_CLASS_IDS):
        raise ValueError(f"Expected a four-channel mask at {path}, got shape {mask.shape}")
    return (mask > 0).astype(np.uint8)


class MultiLabelSteelTileDataset(Dataset):
    def __init__(self, tiles_csv, img_dir, multilabel_mask_dir, split: str = "train",
                 tile_size: int | Sequence[int] = 256, use_clahe: bool = True,
                 augment: bool = False, aug_strength: str = "medium",
                 normalize_imagenet: bool = True,
                 image_mean: Sequence[float] = (0.485, 0.456, 0.406),
                 image_std: Sequence[float] = (0.229, 0.224, 0.225),
                 rows: pd.DataFrame | None = None,
                 cache_dir: str | Path | None = None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(multilabel_mask_dir)
        if isinstance(tile_size, int):
            self.tile_shape = (tile_size, tile_size)
        elif len(tile_size) == 2:
            self.tile_shape = (int(tile_size[0]), int(tile_size[1]))
        else:
            raise ValueError("tile_size must be an integer or (height, width)")
        if min(self.tile_shape) <= 0:
            raise ValueError("tile dimensions must be positive")
        self.tile_size = (
            self.tile_shape[0] if self.tile_shape[0] == self.tile_shape[1]
            else self.tile_shape)
        self.use_clahe = use_clahe
        self.normalize_imagenet = normalize_imagenet
        if len(image_mean) != 3 or len(image_std) != 3 or any(value <= 0 for value in image_std):
            raise ValueError("Image normalization mean/std must each contain three values")
        self.image_mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        self.transform = (get_train_transforms(
            aug_strength, rectangular=self.tile_shape[0] != self.tile_shape[1])
            if augment else None)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._cached_images = None
        self._cached_masks = None

        tiles = rows.copy() if rows is not None else pd.read_csv(tiles_csv)
        if "split" in tiles:
            tiles = tiles[tiles["split"] == split]
        self.rows = tiles.reset_index(drop=True)
        if self.rows.empty:
            raise ValueError(f"No tiles for split={split!r} in {tiles_csv}")
        self._cache_indices = None
        if self.cache_dir is not None:
            manifest_path = self.cache_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Tile cache manifest is missing: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("state") != "complete":
                raise ValueError(f"Tile cache is not complete: {self.cache_dir}")
            if tuple(manifest.get("spec", {}).get("tile_shape", ())) != self.tile_shape:
                raise ValueError(
                    f"Tile cache shape does not match dataset {self.tile_shape}")
            index_by_key = {
                (str(item["split"]), str(item["image_id"]),
                 int(item["y"]), int(item["x"])): int(item["index"])
                for item in manifest["entries"]
            }
            missing = []
            indices = []
            for _, row in self.rows.iterrows():
                key = (str(row["split"]), str(row["image_id"]),
                       int(row["y"]), int(row["x"]))
                if key not in index_by_key:
                    missing.append(key)
                else:
                    indices.append(index_by_key[key])
            if missing:
                raise ValueError(
                    f"Tile cache does not include {len(missing)} selected "
                    "train/validation tiles; rebuild it.")
            self._cache_indices = indices

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cached_images"] = None
        state["_cached_masks"] = None
        return state

    def _open_cache(self) -> None:
        if self.cache_dir is None:
            return
        if self._cached_images is None:
            self._cached_images = np.load(
                self.cache_dir / "images.npy", mmap_mode="r")
            self._cached_masks = np.load(
                self.cache_dir / "masks.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows.iloc[index]
        image_id = str(row["image_id"])
        if self.cache_dir is not None:
            self._open_cache()
            cache_index = self._cache_indices[index]
            image = np.array(self._cached_images[cache_index], copy=True)
            mask = np.array(self._cached_masks[cache_index], copy=True)
        else:
            image_path = self.img_dir / image_id
            image = (read_grayscale_clahe(image_path) if self.use_clahe
                     else read_grayscale(image_path))
            mask_path = self.mask_dir / f"{Path(image_id).stem}.png"
            mask = read_multilabel_mask(mask_path)
            image = extract_rect_tile(
                image, int(row["y"]), int(row["x"]),
                self.tile_shape, pad_value=0).copy()
            mask = extract_rect_tile(
                mask, int(row["y"]), int(row["x"]),
                self.tile_shape, pad_value=0).copy()
        image = image_to_3ch(image)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
        if mask.ndim != 3 or mask.shape[2] != len(DEFECT_CLASS_IDS):
            raise ValueError(f"Augmentation changed target to unexpected shape {mask.shape}")

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))).float().div_(255.0)
        if self.normalize_imagenet:
            image_tensor.sub_(self.image_mean).div_(self.image_std)
        target_tensor = torch.from_numpy(
            np.ascontiguousarray(mask.transpose(2, 0, 1))).float()
        return image_tensor, target_tensor

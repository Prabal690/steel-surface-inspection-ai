"""Ground-truth checked, per-epoch empty-tile subsampling."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from torch.utils.data import Sampler

from src.config import PROJECT_ROOT
from src.tiling import extract_rect_tile


def _cache_index_by_key(cache_dir: Path) -> tuple[dict[tuple[str, str, int, int], int],
                                                 np.ndarray]:
    manifest = json.loads(
        (cache_dir / "manifest.json").read_text(encoding="utf-8"))
    indices = {
        (str(row["split"]), str(row["image_id"]), int(row["y"]), int(row["x"])):
        int(row["index"])
        for row in manifest["entries"]
    }
    return indices, np.load(cache_dir / "masks.npy", mmap_mode="r")


def inspect_training_tiles(
    rows: Sequence[dict[str, Any]],
    mask_dir: str | Path,
    tile_shape: tuple[int, int],
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prove per-channel tile pixel conservation and classify every tile."""
    if not rows:
        raise ValueError("Training selection contains no tiles")
    masks_root = Path(mask_dir)
    tile_height, tile_width = map(int, tile_shape)
    if min(tile_height, tile_width) <= 0:
        raise ValueError("Tile dimensions must be positive")
    cache_indices = None
    cached_masks = None
    if cache_dir is not None:
        cache_indices, cached_masks = _cache_index_by_key(Path(cache_dir))

    empty_flags = np.zeros(len(rows), dtype=bool)
    tile_channel_pixels = np.zeros(4, dtype=np.int64)
    full_channel_pixels = np.zeros(4, dtype=np.int64)
    tile_coverage_pixels = 0
    full_image_pixels = 0
    rows_by_image: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = {}
    for index, row in enumerate(rows):
        rows_by_image.setdefault(
            (str(row["split"]), str(row["image_id"])), []).append((index, row))

    for (split, image_id), image_rows in rows_by_image.items():
        mask_path = masks_root / f"{Path(image_id).stem}.png"
        full_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if full_mask is None:
            raise FileNotFoundError(f"Could not read training ground-truth mask: {mask_path}")
        if full_mask.ndim != 3 or full_mask.shape[2] != 4:
            raise ValueError(
                f"Expected a four-channel mask at {mask_path}; got {full_mask.shape}")
        full_mask = (full_mask > 0).astype(np.uint8)
        full_image_pixels += int(full_mask.shape[0] * full_mask.shape[1])
        image_full_counts = np.count_nonzero(full_mask, axis=(0, 1))
        full_channel_pixels += image_full_counts
        image_tile_counts = np.zeros(4, dtype=np.int64)
        image_coverage = np.zeros(full_mask.shape[:2], dtype=bool)
        for index, row in image_rows:
            if cache_indices is not None and cached_masks is not None:
                key = (split, image_id, int(row["y"]), int(row["x"]))
                if key not in cache_indices:
                    raise ValueError(
                        f"Tile cache lacks ground-truth training tile {key}")
                tile_mask = np.array(
                    cached_masks[cache_indices[key]], copy=False)
            else:
                tile_mask = extract_rect_tile(
                    full_mask, int(row["y"]), int(row["x"]),
                    (tile_height, tile_width), pad_value=0)
            if tile_mask.shape != (tile_height, tile_width, 4):
                raise ValueError(
                    f"Unexpected tile mask shape {tile_mask.shape} for {image_id}")
            empty_flags[index] = not bool(np.any(tile_mask))
            channel_pixels = np.count_nonzero(tile_mask, axis=(0, 1))
            image_tile_counts += channel_pixels
            tile_channel_pixels += channel_pixels
            y, x = int(row["y"]), int(row["x"])
            y2 = min(y + tile_height, image_coverage.shape[0])
            x2 = min(x + tile_width, image_coverage.shape[1])
            if y2 > y and x2 > x:
                image_coverage[y:y2, x:x2] = True
        tile_coverage_pixels += int(image_coverage.sum())
        if not np.array_equal(image_tile_counts, image_full_counts):
            raise ValueError(
                f"Training tile mask coverage mismatch for {image_id}: "
                f"tiles={image_tile_counts.tolist()}, "
                f"full={image_full_counts.tolist()}")
        if not np.all(image_coverage):
            raise ValueError(
                f"Training tiles do not cover every pixel of {image_id}; "
                "rebuild the tile manifest/cache before training")

    if not np.array_equal(tile_channel_pixels, full_channel_pixels):
        raise ValueError(
            "Training tile defect-pixel conservation failed: "
            f"tiles={tile_channel_pixels.tolist()}, "
            f"full={full_channel_pixels.tolist()}")
    defect = ~empty_flags
    return {
        "empty_flags": empty_flags,
        "defect_tile_count": int(defect.sum()),
        "empty_available": int(empty_flags.sum()),
        "total_tiles": len(rows),
        "tile_defect_pixels_per_channel": tile_channel_pixels.tolist(),
        "full_mask_defect_pixels_per_channel": full_channel_pixels.tolist(),
        "tile_defect_pixels": int(tile_channel_pixels.sum()),
        "full_mask_defect_pixels": int(full_channel_pixels.sum()),
        "tile_coverage_pixels": tile_coverage_pixels,
        "full_image_pixels": full_image_pixels,
        "pixel_conservation_passed": True,
        "test_split_used": False,
    }


def select_epoch_tiles(
    empty_flags: Sequence[bool],
    empty_fraction: float,
    seed: int,
    epoch: int,
    hard_negative_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Keep all non-empty tiles and sample fresh empty tiles without replacement."""
    fraction = float(empty_fraction)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("empty_fraction must be between 0 and 1")
    empty = np.asarray(empty_flags, dtype=bool)
    defect_indices = np.flatnonzero(~empty)
    empty_indices = np.flatnonzero(empty)
    count = int(math.ceil(len(empty_indices) * fraction)) if fraction else 0
    count = min(count, len(empty_indices))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
    weights = None
    if hard_negative_weights is not None:
        provided = np.asarray(hard_negative_weights, dtype=np.float64)
        if provided.shape != empty.shape:
            raise ValueError("Hard-negative weights must have one value per training tile")
        weights = provided[empty_indices]
        if not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Hard-negative weights must be finite and non-negative")
        if count and weights.sum() <= 0:
            raise ValueError("Selected empty-tile hard-negative weights sum to zero")
        if count and len(empty_indices) > count:
            weights = weights / weights.sum()
        else:
            weights = None
    sampled_empty = (
        rng.choice(empty_indices, size=count, replace=False, p=weights)
        if count else np.empty(0, dtype=np.int64)
    )
    selected = np.concatenate((defect_indices, sampled_empty)).astype(
        np.int64, copy=False)
    if not len(selected):
        raise ValueError(
            "The selected epoch would contain no tiles; increase --empty-fraction "
            "or select a training subset containing defects")
    rng.shuffle(selected)
    dropped = np.setdiff1d(np.arange(len(empty)), selected, assume_unique=False)
    if np.any(~empty[dropped]):
        raise AssertionError("Internal error: a defective tile was dropped")
    return {
        "indices": selected.tolist(),
        "defect_tile_count": int(len(defect_indices)),
        "empty_sampled": int(len(sampled_empty)),
        "empty_available": int(len(empty_indices)),
        "dropped_tile_count": int(len(dropped)),
        "dropped_tiles_all_empty": bool(np.all(empty[dropped])),
    }


def select_training_validation_rows(
    rows: Sequence[dict[str, Any]],
    validation_selection: dict[str, Any],
    subset_percent: float,
) -> list[dict[str, Any]]:
    percent = float(subset_percent)
    if not math.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError("Training validation subset must be greater than 0 and at most 100")
    image_ids = validation_selection["image_ids"]
    count = min(len(image_ids), max(1, math.ceil(len(image_ids) * percent / 100)))
    selected_ids = set(image_ids[:count])
    return [row for row in rows if str(row["image_id"]) in selected_ids]


def load_hard_negative_weights(
    path: str | Path | None, rows: Sequence[dict[str, Any]]
) -> np.ndarray | None:
    if path is None:
        return None
    source = Path(path)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    if not source.is_file():
        raise FileNotFoundError(f"Hard-negative weight file not found: {source}")
    document = json.loads(source.read_text(encoding="utf-8"))
    weights_map = document.get("weights", document)
    if not isinstance(weights_map, dict):
        raise ValueError("Hard-negative weight JSON must be a tile-key mapping")
    weights = []
    for row in rows:
        key = "|".join((
            str(row["split"]), str(row["image_id"]),
            str(int(row["x"])), str(int(row["y"]))))
        value = float(weights_map.get(key, 1.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid hard-negative weight {value} for tile {key}")
        weights.append(value)
    return np.asarray(weights, dtype=np.float64)


class EmptyTileEpochSampler(Sampler[int]):
    def __init__(
        self,
        empty_flags: Sequence[bool],
        empty_fraction: float = 0.15,
        seed: int = 42,
        hard_negative_weights: Sequence[float] | None = None,
    ):
        self.empty_flags = np.asarray(empty_flags, dtype=bool)
        self.empty_fraction = float(empty_fraction)
        self.seed = int(seed)
        self.hard_negative_weights = hard_negative_weights
        self.epoch = 0
        self.selection = select_epoch_tiles(
            self.empty_flags, self.empty_fraction, self.seed, self.epoch,
            self.hard_negative_weights)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.selection = select_epoch_tiles(
            self.empty_flags, self.empty_fraction, self.seed, self.epoch,
            self.hard_negative_weights)

    def __iter__(self):
        return iter(self.selection["indices"])

    def __len__(self) -> int:
        return len(self.selection["indices"])

"""Deterministic, nested, image-level stratified dataset selection."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.experiment_console.config import PROJECT_ROOT, parse_tile_shape

CLASS_IDS = (1, 2, 3, 4)


def read_split_records(splits_csv: str | Path, split: str) -> list[dict[str, str]]:
    """Read IDs and label signatures from an existing split without changing it."""
    path = Path(splits_csv)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}; prepare data first")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "split", "signature"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        rows = [
            {"image_id": str(row["image_id"]), "signature": str(row["signature"] or "normal")}
            for row in reader if row["split"] == split
        ]
    if not rows:
        raise ValueError(f"No images found for split={split!r} in {path}")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError(f"Split manifest contains duplicate image IDs for {split}")
    return rows


def _signature_classes(signature: str) -> tuple[int, ...]:
    value = signature.strip().lower()
    if not value or value == "normal":
        return ()
    try:
        classes = tuple(sorted({int(part) for part in value.split("+") if part}))
    except ValueError as exc:
        raise ValueError(f"Invalid label signature {signature!r}") from exc
    if any(class_id not in CLASS_IDS for class_id in classes):
        raise ValueError(f"Label signature contains unknown class: {signature!r}")
    return classes


def nested_stratified_order(
    records: list[dict[str, str]], seed: int
) -> list[dict[str, str]]:
    """Create one deterministic ordering whose every prefix approximates label ratios."""
    if not records:
        return []
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        _signature_classes(row["signature"])
        groups[row["signature"].strip().lower() or "normal"].append(row)
    signatures = sorted(groups)
    for signature in signatures:
        rng.shuffle(groups[signature])
    total = len(records)
    original_sizes = {signature: len(group) for signature, group in groups.items()}
    selected_per_signature = {signature: 0 for signature in signatures}
    ordered = []
    for selected_count in range(total):
        next_count = selected_count + 1
        deficits = {
            signature: next_count * original_sizes[signature] / total
            - selected_per_signature[signature]
            for signature in signatures if groups[signature]
        }
        highest = max(deficits.values())
        candidates = [key for key, deficit in deficits.items()
                      if math.isclose(deficit, highest, rel_tol=0.0, abs_tol=1e-12)]
        signature = candidates[rng.randrange(len(candidates))]
        ordered.append(groups[signature].pop())
        selected_per_signature[signature] += 1
    return ordered


def select_image_subset(
    records: list[dict[str, str]],
    percent: float,
    seed: int,
    tile_shape: tuple[int, int],
    image_shape: tuple[int, int],
) -> dict[str, Any]:
    """Select a nested prefix of original image IDs and report exact support."""
    if not math.isfinite(float(percent)) or not 0 < float(percent) <= 100:
        raise ValueError("Dataset percentage must be greater than 0 and at most 100")
    ordered = nested_stratified_order(records, seed)
    count = min(len(ordered), max(1, math.ceil(len(ordered) * float(percent) / 100)))
    selected = ordered[:count]
    positive = {class_id: 0 for class_id in CLASS_IDS}
    normal = 0
    defective = 0
    for row in selected:
        classes = _signature_classes(row["signature"])
        if not classes:
            normal += 1
        else:
            defective += 1
        for class_id in classes:
            positive[class_id] += 1
    height, width = image_shape
    tile_height, tile_width = parse_tile_shape(tile_shape)
    tiles_per_image = math.ceil(height / tile_height) * math.ceil(width / tile_width)
    image_ids = [row["image_id"] for row in selected]
    digest = hashlib.sha256("\n".join(image_ids).encode("utf-8")).hexdigest()
    warnings = []
    for class_id, support in positive.items():
        if support < 5:
            warnings.append(
                f"class_{class_id} has only {support} positive images in this subset; "
                "rare-class evaluation is unreliable")
    return {
        "split": selected[0].get("split", "train") if selected else "",
        "requested_percent": float(percent),
        "available_images": len(records),
        "selected_images": len(image_ids),
        "selected_tiles": len(image_ids) * tiles_per_image,
        "tiles_per_image": tiles_per_image,
        "tile_shape": [tile_height, tile_width],
        "image_shape": [height, width],
        "class_positive_images": {f"class_{key}": value for key, value in positive.items()},
        "normal_images": normal,
        "defective_images": defective,
        "seed": int(seed),
        "image_ids": image_ids,
        "image_ids_sha256": digest,
        "warnings": warnings,
    }


def select_split(
    splits_csv: str | Path,
    split: str,
    percent: float,
    seed: int,
    tile_shape: tuple[int, int],
    image_shape: tuple[int, int],
) -> dict[str, Any]:
    records = read_split_records(splits_csv, split)
    result = select_image_subset(records, percent, seed, tile_shape, image_shape)
    result["split"] = split
    return result


def tile_rows_for_selection(
    tiles_csv: str | Path,
    selection: dict[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    """Generate an in-memory non-overlapping grid for selected original images."""
    path = Path(tiles_csv)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Tile manifest not found: {path}; prepare data first")
    tile_height, tile_width = selection["tile_shape"]
    image_height, image_width = selection["image_shape"]
    rows = []
    for image_id in selection["image_ids"]:
        for y in range(0, image_height, tile_height):
            for x in range(0, image_width, tile_width):
                rows.append({
                    "image_id": image_id,
                    "split": split,
                    "x": x,
                    "y": y,
                })
    if not rows:
        raise ValueError(f"No {split} tile rows match the selected image IDs")
    return rows


def compute_multilabel_tile_weights(
    rows: list[dict[str, Any]],
    mask_dir: str | Path,
    tile_shape: tuple[int, int],
    rare_boost: dict[int, float] | None = None,
) -> np.ndarray:
    """Compute rare-aware tile weights for exactly the selected tiles."""
    mask_dir = Path(mask_dir)
    tile_height, tile_width = parse_tile_shape(tile_shape)
    boosts = rare_boost or {}
    weights = np.ones(len(rows), dtype=np.float64)
    rows_by_image: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        rows_by_image[str(row["image_id"])].append((index, row))
    for image_id, image_rows in rows_by_image.items():
        mask_path = mask_dir / f"{Path(image_id).stem}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"Could not read multi-label mask: {mask_path}")
        if mask.ndim != 3 or mask.shape[2] != 4:
            raise ValueError(f"Expected a four-channel mask at {mask_path}; got {mask.shape}")
        for index, row in image_rows:
            y, x = int(row["y"]), int(row["x"])
            crop = mask[y:y + tile_height, x:x + tile_width]
            if crop.size == 0:
                continue
            present = np.flatnonzero(np.any(crop > 0, axis=(0, 1))) + 1
            if present.size:
                rarest_boost = max(float(boosts.get(int(value), 1.0)) for value in present)
                defect_fraction = float(np.count_nonzero(crop)) / (
                    tile_height * tile_width)
                weights[index] = 3.0 * rarest_boost * (0.5 + defect_fraction)
    return weights


def save_selection_manifest(path: str | Path, train: dict[str, Any],
                            validation: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps({
        "train": train,
        "validation": validation,
        "test_split_used": False,
    }, indent=2), encoding="utf-8")
    temporary.replace(destination)

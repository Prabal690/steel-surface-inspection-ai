"""Rebuild image-level splits around verified near-duplicate groups."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prepare_data import stratified_split
from src.constants import DEFECT_CLASS_IDS


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def atomic_write_json(value: dict, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--multilabel-mask-dir", default="data/processed/multilabel_masks")
    parser.add_argument("--mask-dir", default="data/processed/masks")
    parser.add_argument("--groups", default="data/processed/near_duplicate_groups.csv")
    parser.add_argument("--val-frac", type=float, default=0.115)
    parser.add_argument("--test-frac", type=float, default=0.115)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    splits_path = processed_dir / "splits.csv"
    tiles_path = processed_dir / "tiles.csv"
    splits = pd.read_csv(splits_path)
    tiles = pd.read_csv(tiles_path)
    groups_frame = pd.read_csv(args.groups)
    if not {"image_id", "split", "signature"}.issubset(splits.columns):
        raise ValueError(f"{splits_path} must contain image_id, split, and signature")
    if not {"image_id", "duplicate_group"}.issubset(groups_frame.columns):
        raise ValueError(f"{args.groups} must contain image_id and duplicate_group")
    if not {"image_id", "split"}.issubset(tiles.columns):
        raise ValueError(f"{tiles_path} must contain image_id and split")

    image_ids = splits["image_id"].astype(str).tolist()
    signatures = dict(zip(image_ids, splits["signature"].astype(str)))
    duplicate_groups = []
    conflicting_image_ids = set()
    conflict_rows = []
    image_by_stem = {Path(image_id).stem: image_id for image_id in image_ids}
    for group_id, group in groups_frame.groupby("duplicate_group", sort=True):
        members = [image_by_stem[Path(value).stem]
                   for value in group["image_id"].astype(str)
                   if Path(value).stem in image_by_stem]
        if len(members) < 2:
            continue
        member_signatures = {signatures[image_id] for image_id in members}
        if len(member_signatures) > 1:
            reason = (
                f"Near-duplicate group {group_id} has conflicting class signatures "
                f"{sorted(member_signatures)}; review annotations before training")
            for image_id in members:
                conflict_rows.append({"image_id": image_id, "reason": reason})
                conflicting_image_ids.add(image_id)
        else:
            duplicate_groups.append(members)

    image_ids = [image_id for image_id in image_ids
                 if image_id not in conflicting_image_ids]
    signatures = {image_id: signatures[image_id] for image_id in image_ids}
    split_of = stratified_split(
        image_ids, signatures, args.val_frac, args.test_frac, args.seed,
        duplicate_groups=duplicate_groups)
    if set(split_of) != set(image_ids):
        raise ValueError("Rebuilt split assignments do not cover every prepared image")

    splits = splits[~splits["image_id"].astype(str).isin(conflicting_image_ids)].copy()
    tiles = tiles[~tiles["image_id"].astype(str).isin(conflicting_image_ids)].copy()
    old_splits = dict(zip(image_ids, splits["split"].astype(str)))
    changed = [image_id for image_id in image_ids
               if old_splits[image_id] != split_of[image_id]]
    splits["split"] = splits["image_id"].astype(str).map(split_of)
    tiles["split"] = tiles["image_id"].astype(str).map(split_of)
    if tiles["split"].isna().any():
        missing = tiles.loc[tiles["split"].isna(), "image_id"].astype(str).unique().tolist()
        raise ValueError(f"Tiles reference images missing from splits: {missing[:10]}")

    legacy_stats: dict[str, dict] = {}
    multilabel_stats: dict[str, dict] = {}
    overlap_pair_pixels = {
        f"{class_a}+{class_b}": 0
        for index, class_a in enumerate(DEFECT_CLASS_IDS)
        for class_b in DEFECT_CLASS_IDS[index + 1:]
    }
    images_with_overlaps = 0
    for image_id in image_ids:
        stem = Path(image_id).stem
        split = split_of[image_id]
        legacy_path = Path(args.mask_dir) / f"{stem}.png"
        multilabel_path = Path(args.multilabel_mask_dir) / f"{stem}.png"
        legacy = cv2.imread(str(legacy_path), cv2.IMREAD_UNCHANGED)
        multilabel = cv2.imread(str(multilabel_path), cv2.IMREAD_UNCHANGED)
        if legacy is None or legacy.ndim != 2:
            raise OSError(f"Could not read legacy mask: {legacy_path}")
        if (multilabel is None or multilabel.shape != (*legacy.shape, len(DEFECT_CLASS_IDS))):
            raise OSError(f"Could not read four-channel mask: {multilabel_path}")

        legacy_split = legacy_stats.setdefault(
            split, {"images": 0, "pixels": np.zeros(5, dtype=np.int64)})
        legacy_split["images"] += 1
        legacy_split["pixels"] += np.bincount(legacy.ravel(), minlength=5)

        binary = multilabel > 0
        multi_split = multilabel_stats.setdefault(
            split, {"images": 0, "class_pixels": np.zeros(4, dtype=np.int64),
                    "class_images": np.zeros(4, dtype=np.int64), "overlap_pixels": 0})
        multi_split["images"] += 1
        multi_split["class_pixels"] += binary.sum(axis=(0, 1))
        multi_split["class_images"] += binary.any(axis=(0, 1))
        overlap = binary.sum(axis=2) > 1
        multi_split["overlap_pixels"] += int(overlap.sum())
        images_with_overlaps += int(overlap.any())
        for index, class_a in enumerate(DEFECT_CLASS_IDS):
            for other_index in range(index + 1, len(DEFECT_CLASS_IDS)):
                class_b = DEFECT_CLASS_IDS[other_index]
                overlap_pair_pixels[f"{class_a}+{class_b}"] += int(
                    (binary[:, :, index] & binary[:, :, other_index]).sum())

    stats_out = {}
    for split, data in legacy_stats.items():
        total = int(data["pixels"].sum())
        stats_out[split] = {
            "images": data["images"],
            "background_pct": round(100 * float(data["pixels"][0]) / max(total, 1), 2),
            "defect_pct": round(100 * float(data["pixels"][1:].sum()) / max(total, 1), 2),
            "class_pixels": {str(class_id): int(data["pixels"][class_id])
                             for class_id in range(5)},
        }
    multilabel_stats_out = {}
    for split, data in multilabel_stats.items():
        multilabel_stats_out[split] = {
            "images": data["images"],
            "class_pixels": {str(class_id): int(data["class_pixels"][index])
                             for index, class_id in enumerate(DEFECT_CLASS_IDS)},
            "positive_images": {str(class_id): int(data["class_images"][index])
                                for index, class_id in enumerate(DEFECT_CLASS_IDS)},
            "overlap_pixels": data["overlap_pixels"],
        }
    multilabel_stats_out["overlap_pixels_by_class_pair"] = overlap_pair_pixels
    multilabel_stats_out["images_with_overlapping_classes"] = images_with_overlaps

    atomic_write_csv(splits, splits_path)
    atomic_write_csv(tiles, tiles_path)
    atomic_write_json(stats_out, processed_dir / "stats.json")
    atomic_write_json(multilabel_stats_out, processed_dir / "multilabel_stats.json")
    quarantine_path = processed_dir / "quarantined_images.csv"
    prior_quarantine = (pd.read_csv(quarantine_path) if quarantine_path.exists()
                        else pd.DataFrame(columns=["image_id", "reason"]))
    combined_quarantine = pd.concat(
        [prior_quarantine, pd.DataFrame(conflict_rows, columns=["image_id", "reason"])],
        ignore_index=True).drop_duplicates(subset=["image_id"], keep="first")
    atomic_write_csv(combined_quarantine, quarantine_path)
    counts = splits["split"].value_counts().to_dict()
    print(json.dumps({
        "verified_duplicate_groups": len(duplicate_groups),
        "images_moved_between_splits": len(changed),
        "conflicting_duplicate_images_quarantined": len(conflicting_image_ids),
        "split_image_counts": counts,
        "stats_rebuilt": True,
    }, indent=2))


if __name__ == "__main__":
    main()

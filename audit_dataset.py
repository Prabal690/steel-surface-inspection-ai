"""Audit raw Severstal images/annotations and prepared image-level splits.

Writes a machine-readable report with coverage, image integrity, RLE validity,
class support, overlap, exact duplicates, and perceptual-hash candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.constants import DEFECT_CLASS_IDS
from src.rle import decode_rle

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PHASH_POPCOUNT = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(image: np.ndarray) -> np.uint64:
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8]
    median = np.median(low.reshape(-1)[1:])
    bits = low.reshape(-1) > median
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return np.uint64(value)


def hamming_distances(values: np.ndarray, reference: np.uint64) -> np.ndarray:
    xor = np.bitwise_xor(values, reference)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(xor)
    return PHASH_POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def summarize_areas(values: list[int]) -> dict:
    if not values:
        return {"count": 0}
    quantiles = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "count": len(values),
        "min": int(quantiles[0]),
        "p25": float(quantiles[1]),
        "median": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
        "max": int(quantiles[5]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img-dir", default="data/raw/images")
    parser.add_argument("--csv", default="data/raw/train.csv")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--quarantine", default="data/processed/quarantined_images.csv")
    parser.add_argument("--out", default="data/processed/audit_report.json")
    parser.add_argument("--groups-out", default="data/processed/near_duplicate_groups.csv")
    parser.add_argument("--expected-images", type=int, default=12568)
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--near-duplicate-mae-threshold", type=float, default=0.1)
    args = parser.parse_args()
    if not 0 <= args.phash_threshold <= 64:
        raise ValueError("--phash-threshold must be between 0 and 64")
    if args.near_duplicate_mae_threshold < 0:
        raise ValueError("--near-duplicate-mae-threshold cannot be negative")

    img_dir = Path(args.img_dir)
    image_paths = sorted(p for p in img_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    paths_by_stem: dict[str, list[Path]] = defaultdict(list)
    for path in image_paths:
        paths_by_stem[path.stem].append(path)
    stems = set(paths_by_stem)

    image_shapes: Counter = Counter()
    image_sizes: list[int] = []
    image_means: list[float] = []
    unreadable_images: list[str] = []
    exact_hashes: dict[str, list[str]] = defaultdict(list)
    hashes = []
    shape_by_stem = {}
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            unreadable_images.append(path.name)
            hashes.append(np.uint64(0))
            continue
        image_shapes[tuple(int(v) for v in image.shape)] += 1
        shape_by_stem[path.stem] = image.shape
        image_sizes.append(path.stat().st_size)
        image_means.append(float(image.mean()))
        exact_hashes[file_sha256(path)].append(path.name)
        hashes.append(perceptual_hash(image))
    hashes_array = np.asarray(hashes, dtype=np.uint64)

    df = pd.read_csv(args.csv)
    lower = {str(column).strip().lower(): column for column in df.columns}
    required = {"imageid", "classid", "encodedpixels"}
    if not required.issubset(lower):
        raise ValueError(f"{args.csv} must contain ImageId, ClassId, EncodedPixels")
    id_column, class_column, rle_column = (
        lower["imageid"], lower["classid"], lower["encodedpixels"])

    annotation_issues = []
    annotation_rows: dict[str, dict[int, list[str | None]]] = defaultdict(
        lambda: defaultdict(list))
    class_row_counts: Counter = Counter()
    duplicate_image_class_rows = 0
    seen_pairs: set[tuple[str, int]] = set()
    for row_index, row in df.iterrows():
        image_id = row[id_column]
        class_value = row[class_column]
        if pd.isna(image_id) or pd.isna(class_value):
            annotation_issues.append({
                "row": int(row_index), "image_id": None, "class_id": None,
                "reason": "missing image ID or class ID",
            })
            continue
        try:
            class_id = int(class_value)
        except (TypeError, ValueError):
            annotation_issues.append({
                "row": int(row_index), "image_id": str(image_id), "class_id": str(class_value),
                "reason": "class ID is not an integer",
            })
            continue
        if class_id not in DEFECT_CLASS_IDS:
            annotation_issues.append({
                "row": int(row_index), "image_id": str(image_id), "class_id": class_id,
                "reason": "class ID outside 1..4",
            })
            continue
        stem = Path(str(image_id)).stem
        pair = (stem, class_id)
        if pair in seen_pairs:
            duplicate_image_class_rows += 1
        seen_pairs.add(pair)
        annotation_rows[stem][class_id].append(
            None if pd.isna(row[rle_column]) else str(row[rle_column]))
        class_row_counts[class_id] += 1

    missing_annotated_images = sorted(set(annotation_rows) - stems)
    area_counts: dict[int, list[int]] = {class_id: [] for class_id in DEFECT_CLASS_IDS}
    positive_images: Counter = Counter()
    positive_pixels: Counter = Counter()
    observed_signatures: dict[str, str] = {}
    overlap_pair_pixels: Counter = Counter()
    overlap_image_count = 0
    malformed_rle_images: set[str] = set()
    for stem, class_entries in annotation_rows.items():
        shape = shape_by_stem.get(stem)
        if shape is None:
            continue
        class_masks = {}
        for class_id, rles in class_entries.items():
            combined = np.zeros(shape, dtype=np.uint8)
            for rle in rles:
                try:
                    decoded = decode_rle(rle, shape)
                except (TypeError, ValueError) as exc:
                    malformed_rle_images.add(stem)
                    annotation_issues.append({
                        "row": None, "image_id": paths_by_stem[stem][0].name,
                        "class_id": class_id, "reason": f"invalid RLE: {exc}",
                    })
                    continue
                combined |= decoded
            class_masks[class_id] = combined

        if stem in malformed_rle_images:
            del class_masks
            continue

        for class_id, combined in class_masks.items():
            area = int(combined.sum())
            if area:
                area_counts[class_id].append(area)
                positive_images[class_id] += 1
                positive_pixels[class_id] += area
        present_classes = sorted(
            class_id for class_id, combined in class_masks.items() if combined.any())
        observed_signatures[stem] = (
            "+".join(str(class_id) for class_id in present_classes)
            if present_classes else "normal")

        classes = sorted(class_masks)
        image_has_overlap = False
        for index, class_a in enumerate(classes):
            for class_b in classes[index + 1:]:
                overlap = int((class_masks[class_a] & class_masks[class_b]).sum())
                if overlap:
                    overlap_pair_pixels[f"{class_a}+{class_b}"] += overlap
                    image_has_overlap = True
        overlap_image_count += int(image_has_overlap)
        del class_masks

    split_by_stem: dict[str, str] = {}
    split_leaks = []
    duplicate_split_rows = []
    split_path = Path(args.splits)
    if split_path.exists():
        splits = pd.read_csv(split_path)
        if {"image_id", "split"}.issubset(splits.columns):
            split_groups = splits.assign(
                    stem=splits["image_id"].astype(str).map(lambda value: Path(value).stem)
            ).groupby("stem")
            for stem, group in split_groups:
                split_names = sorted(set(group["split"].astype(str)))
                if len(group) > 1:
                    duplicate_split_rows.append(stem)
                if len(split_names) > 1:
                    split_leaks.append({"image_id": stem, "splits": split_names})
                split_by_stem[stem] = split_names[0]

    quarantine_path = Path(args.quarantine)
    quarantined_stems = set()
    if quarantine_path.exists():
        quarantine_df = pd.read_csv(quarantine_path)
        if "image_id" in quarantine_df:
            quarantined_stems = {
                Path(str(value)).stem for value in quarantine_df["image_id"].dropna()
            }

    exact_duplicate_groups = [
        sorted(names) for names in exact_hashes.values() if len(names) > 1
    ]
    exact_cross_split = []
    for group in exact_duplicate_groups:
        group_splits = sorted({split_by_stem.get(Path(name).stem) for name in group})
        if len([name for name in group_splits if name is not None]) > 1:
            exact_cross_split.append({"images": group, "splits": group_splits})

    near_pair_count = 0
    near_cross_split_count = 0
    near_cross_split = []
    confirmed_near_pairs = []
    unreadable_set = set(unreadable_images)
    for index in range(len(hashes_array)):
        if image_paths[index].name in unreadable_set:
            continue
        distances = hamming_distances(hashes_array[index + 1:], hashes_array[index])
        close = np.flatnonzero(distances <= args.phash_threshold)
        for offset in close:
            other_index = index + 1 + int(offset)
            near_pair_count += 1
            split_a = split_by_stem.get(image_paths[index].stem)
            split_b = split_by_stem.get(image_paths[other_index].stem)
            image_a = cv2.imread(str(image_paths[index]), cv2.IMREAD_GRAYSCALE)
            image_b = cv2.imread(str(image_paths[other_index]), cv2.IMREAD_GRAYSCALE)
            mean_absolute_error = (
                float(np.abs(image_a.astype(np.int16) - image_b.astype(np.int16)).mean())
                if image_a is not None and image_b is not None
                and image_a.shape == image_b.shape else None)
            if (mean_absolute_error is not None
                    and mean_absolute_error <= args.near_duplicate_mae_threshold):
                confirmed_near_pairs.append({
                    "image_a": image_paths[index].name,
                    "image_b": image_paths[other_index].name,
                    "hamming_distance": int(distances[offset]),
                    "mean_absolute_error": mean_absolute_error,
                    "splits": [split_a, split_b],
                })
            if split_a is not None and split_b is not None and split_a != split_b:
                near_cross_split_count += 1
                if len(near_cross_split) < 100:
                    near_cross_split.append({
                        "image_a": image_paths[index].name,
                        "image_b": image_paths[other_index].name,
                        "hamming_distance": int(distances[offset]),
                        "splits": [split_a, split_b],
                    })

    duplicate_parent = {path.stem: path.stem for path in image_paths}

    def find_duplicate_root(stem: str) -> str:
        while duplicate_parent[stem] != stem:
            duplicate_parent[stem] = duplicate_parent[duplicate_parent[stem]]
            stem = duplicate_parent[stem]
        return stem

    for pair in confirmed_near_pairs:
        stem_a = Path(pair["image_a"]).stem
        stem_b = Path(pair["image_b"]).stem
        root_a, root_b = find_duplicate_root(stem_a), find_duplicate_root(stem_b)
        if root_a != root_b:
            duplicate_parent[max(root_a, root_b)] = min(root_a, root_b)
    duplicate_members: dict[str, list[str]] = defaultdict(list)
    for stem in duplicate_parent:
        duplicate_members[find_duplicate_root(stem)].append(stem)
    near_duplicate_groups = sorted(
        [sorted(members) for members in duplicate_members.values() if len(members) > 1])
    near_duplicate_groups_cross_split = []
    duplicate_label_conflicts = []
    for members in near_duplicate_groups:
        member_splits = sorted({
            split_by_stem.get(stem) for stem in members
            if split_by_stem.get(stem) is not None
        })
        if len(member_splits) > 1:
            near_duplicate_groups_cross_split.append({
                "image_ids": [paths_by_stem[stem][0].name for stem in members],
                "splits": member_splits,
            })
        valid_members = [stem for stem in members if stem not in malformed_rle_images]
        if len(valid_members) > 1:
            member_signatures = {
                stem: observed_signatures.get(stem, "normal") for stem in valid_members
            }
            if len(set(member_signatures.values())) > 1:
                duplicate_label_conflicts.append({
                    "image_ids": [paths_by_stem[stem][0].name for stem in members],
                    "class_signatures": {
                        paths_by_stem[stem][0].name: signature
                        for stem, signature in member_signatures.items()
                    },
                })

    images_without_annotations = sorted(stems - set(annotation_rows))
    annotation_coverage = len(set(annotation_rows) & stems)
    unquarantined_malformed_rle = sorted(malformed_rle_images - quarantined_stems)
    duplicate_conflict_stems = {
        Path(image_id).stem
        for conflict in duplicate_label_conflicts
        for image_id in conflict["image_ids"]
    }
    unquarantined_duplicate_conflicts = sorted(
        duplicate_conflict_stems - quarantined_stems)
    unreadable_stems = {Path(name).stem for name in unreadable_images}
    expected_split_stems = stems - unreadable_stems - quarantined_stems
    missing_split_images = sorted(expected_split_stems - set(split_by_stem))
    unknown_split_images = sorted(set(split_by_stem) - stems)
    duplicate_filename_stems = {
        stem: [path.name for path in paths]
        for stem, paths in paths_by_stem.items() if len(paths) > 1
    }
    image_count_mismatch = (
        args.expected_images > 0 and len(image_paths) != args.expected_images)
    failed = bool(
        unreadable_images or missing_annotated_images or split_leaks or exact_cross_split
        or duplicate_filename_stems or unquarantined_malformed_rle or image_count_mismatch
        or missing_split_images or unknown_split_images or duplicate_split_rows
        or not split_path.exists() or near_duplicate_groups_cross_split
        or unquarantined_duplicate_conflicts)
    status = ("FAILED" if failed else
              "PASSED_WITH_ISSUES" if annotation_issues or quarantined_stems
              or duplicate_label_conflicts
              or near_cross_split_count else "PASSED")
    report = {
        "status": status,
        "dataset": {
            "image_files": len(image_paths),
            "expected_image_files": args.expected_images,
            "image_count_matches_expected": not image_count_mismatch,
            "unique_filename_stems": len(stems),
            "duplicate_filename_stems": duplicate_filename_stems,
            "image_shapes": {f"{h}x{w}": count for (h, w), count in image_shapes.items()},
            "unreadable_images": unreadable_images,
            "file_size_bytes": {
                "min": min(image_sizes) if image_sizes else None,
                "median": float(np.median(image_sizes)) if image_sizes else None,
                "max": max(image_sizes) if image_sizes else None,
            },
            "mean_grayscale_intensity": float(np.mean(image_means)) if image_means else None,
        },
        "annotations": {
            "rows": len(df),
            "usable_unique_image_ids": len(annotation_rows),
            "valid_ids_covered_by_images": annotation_coverage,
            "missing_annotated_images": missing_annotated_images,
            "images_without_annotation_rows": len(images_without_annotations),
            "annotation_row_counts_by_class": {
                str(class_id): class_row_counts[class_id] for class_id in DEFECT_CLASS_IDS},
            "positive_images_by_class": {
                str(class_id): positive_images[class_id] for class_id in DEFECT_CLASS_IDS},
            "positive_pixels_by_class": {
                str(class_id): positive_pixels[class_id] for class_id in DEFECT_CLASS_IDS},
            "positive_area_pixels_per_annotation": {
                str(class_id): summarize_areas(area_counts[class_id])
                for class_id in DEFECT_CLASS_IDS},
            "duplicate_image_class_rows": duplicate_image_class_rows,
            "malformed_rle_image_ids": sorted(malformed_rle_images),
            "quarantined_image_ids": sorted(quarantined_stems),
            "unquarantined_malformed_rle_image_ids": unquarantined_malformed_rle,
            "duplicate_label_conflicts": duplicate_label_conflicts,
            "unquarantined_duplicate_label_conflict_image_ids":
                unquarantined_duplicate_conflicts,
            "overlap_images": overlap_image_count,
            "overlap_pixels_by_class_pair": dict(overlap_pair_pixels),
            "issues": annotation_issues,
        },
        "duplicates": {
            "exact_duplicate_groups": exact_duplicate_groups,
            "exact_duplicate_groups_cross_split": exact_cross_split,
            "perceptual_hash_threshold": args.phash_threshold,
            "near_duplicate_candidate_pairs": near_pair_count,
            "near_duplicate_cross_split_pair_count": near_cross_split_count,
            "near_duplicate_candidates_cross_split_examples": near_cross_split,
            "near_duplicate_pixel_mae_threshold": args.near_duplicate_mae_threshold,
            "high_confidence_near_duplicate_pairs": confirmed_near_pairs,
            "high_confidence_near_duplicate_groups": near_duplicate_groups,
            "high_confidence_near_duplicate_groups_cross_split":
                near_duplicate_groups_cross_split,
        },
        "splits": {
            "split_csv_present": split_path.exists(),
            "images_in_splits": len(split_by_stem),
            "images_missing_from_splits": missing_split_images,
            "unknown_images_in_splits": unknown_split_images,
            "duplicate_image_rows": duplicate_split_rows,
            "image_split_leaks": split_leaks,
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    groups_path = Path(args.groups_out)
    groups_path.parent.mkdir(parents=True, exist_ok=True)
    group_rows = [
        {"image_id": paths_by_stem[stem][0].name, "duplicate_group": f"near_dup_{index:03d}"}
        for index, group in enumerate(near_duplicate_groups, start=1)
        for stem in group
    ]
    pd.DataFrame(group_rows, columns=["image_id", "duplicate_group"]).to_csv(
        groups_path, index=False)
    print(json.dumps({
        "status": report["status"],
        "images": len(image_paths),
        "annotation_image_coverage": f"{annotation_coverage}/{len(annotation_rows)}",
        "unreadable_images": len(unreadable_images),
        "invalid_rle_images": len(malformed_rle_images),
        "overlap_images": overlap_image_count,
        "exact_duplicates": len(exact_duplicate_groups),
        "near_duplicate_pairs": near_pair_count,
        "cross_split_near_duplicates": near_cross_split_count,
        "high_confidence_near_duplicate_groups": len(near_duplicate_groups),
        "high_confidence_cross_split_groups": len(near_duplicate_groups_cross_split),
        "duplicate_groups": str(groups_path),
        "images_missing_from_splits": len(missing_split_images),
        "report": str(out_path),
    }, indent=2))
    if report["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

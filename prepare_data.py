"""Step 1 - decode RLE annotations into 5-class masks, split, and tile.

Expected input (Severstal-style Kaggle layout - adjust paths if yours differ):

    data/raw/images/<image_id>.jpg
    data/raw/train.csv          columns: ImageId_ClassId, EncodedPixels
                                (one row per present class; missing rows =
                                normal / defect-free images stay in the data)

Also accepts:  ImageId + ClassId + EncodedPixels, or wide Class_1..Class_4
columns with an ImageId column.

Outputs:
    data/processed/masks/<image_id>.png   uint8 0..4
    data/processed/splits.csv             image_id, split, signature
    data/processed/tiles.csv              image_id, split, x, y (+ tile stats)
    data/processed/stats.json             pixel mix per split (expect ~97.8% bg)

Run:
    python prepare_data.py
    python prepare_data.py --duplicate-groups data/processed/near_duplicate_groups.csv
    python prepare_data.py --img-dir data/raw/images --csv data/raw/train.csv
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.constants import DEFECT_CLASS_IDS
from src.rle import decode_rle
from src.tiling import get_tile_positions


def load_annotations(csv_path: Path) -> dict[str, dict[int, str]]:
    """Return {image_id: {class_id: rle}} from any of the supported layouts."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    annotations: dict[str, dict[int, str]] = {}
    skipped_rows = 0

    def put(image_id, class_id, rle):
        image_id = str(image_id)
        class_id = int(class_id)
        if class_id not in DEFECT_CLASS_IDS:
            raise ValueError(f"Invalid defect class ID {class_id} for {image_id}")
        image_annotations = annotations.setdefault(image_id, {})
        if class_id in image_annotations:
            raise ValueError(f"Duplicate annotation row for image={image_id}, class={class_id}")
        image_annotations[class_id] = rle

    if "imageid_classid" in lower:                       # Severstal long format
        key_col, rle_col = lower["imageid_classid"], lower.get("encodedpixels", df.columns[-1])
        for _, row in df.iterrows():
            if pd.isna(row[key_col]):
                skipped_rows += 1
                continue
            image_id, separator, class_id = str(row[key_col]).rpartition("_")
            if not separator or not image_id or not class_id:
                skipped_rows += 1
                continue
            put(image_id, class_id, row[rle_col])
    elif "imageid" in lower and "classid" in lower:      # generic long format
        id_col, cls_col = lower["imageid"], lower["classid"]
        rle_col = lower.get("encodedpixels", df.columns[-1])
        for _, row in df.iterrows():
            if pd.isna(row[id_col]) or pd.isna(row[cls_col]):
                skipped_rows += 1
                continue
            put(row[id_col], row[cls_col], row[rle_col])
    elif "imageid" in lower:                             # wide format Class_1..4
        id_col = lower["imageid"]
        for _, row in df.iterrows():
            if pd.isna(row[id_col]):
                skipped_rows += 1
                continue
            for cls_id in DEFECT_CLASS_IDS:
                col = lower.get(f"class_{cls_id}") or lower.get(f"class{cls_id}")
                if col is not None and pd.notna(row[col]):
                    put(row[id_col], cls_id, row[col])
    else:
        raise ValueError(
            f"Unrecognised annotation columns {list(df.columns)}. Expected "
            "ImageId_ClassId+EncodedPixels, ImageId+ClassId+EncodedPixels, "
            "or ImageId + Class_1..Class_4.")
    if skipped_rows:
        print(f"WARNING: skipped {skipped_rows} annotation rows with missing or malformed IDs/classes")
    return annotations


def image_shape(img_dir: Path, image_id: str, fallback=(256, 1600)) -> tuple[int, int]:
    candidates = list(img_dir.glob(f"{Path(image_id).stem}.*"))
    for path in candidates:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img.shape
        raise OSError(f"Image exists but cannot be decoded: {path}")
    print(f"WARNING: image not found for {image_id}, assuming shape (h,w)={fallback}")
    return fallback


def stratified_split(image_ids: list[str], signatures: dict[str, str],
                     val_frac: float, test_frac: float, seed: int,
                     duplicate_groups: list[list[str]] | None = None) -> dict[str, str]:
    """Stratify signatures while keeping tiles and verified duplicate groups together."""
    rng = random.Random(seed)
    parent = {image_id: image_id for image_id in image_ids}

    def find_root(image_id: str) -> str:
        while parent[image_id] != image_id:
            parent[image_id] = parent[parent[image_id]]
            image_id = parent[image_id]
        return image_id

    image_by_stem = {Path(image_id).stem: image_id for image_id in image_ids}
    for group in duplicate_groups or []:
        members = [image_by_stem[Path(value).stem] for value in group
                   if Path(value).stem in image_by_stem]
        if len(members) < 2:
            continue
        root = find_root(members[0])
        for image_id in members[1:]:
            other_root = find_root(image_id)
            if root != other_root:
                parent[max(root, other_root)] = min(root, other_root)
                root = find_root(root)

    clusters_by_root: dict[str, list[str]] = {}
    for image_id in image_ids:
        clusters_by_root.setdefault(find_root(image_id), []).append(image_id)

    by_signature: dict[str, list[list[str]]] = {}
    for cluster in clusters_by_root.values():
        classes = {
            class_id
            for image_id in cluster
            for class_id in signatures[image_id].split("+")
            if class_id != "normal"
        }
        cluster_signature = "+".join(sorted(classes, key=int)) if classes else "normal"
        by_signature.setdefault(cluster_signature, []).append(cluster)

    split_of: dict[str, str] = {}
    for clusters in by_signature.values():
        rng.shuffle(clusters)
        total_images = sum(len(cluster) for cluster in clusters)
        n_test = int(round(total_images * test_frac))
        n_val = int(round(total_images * val_frac))
        assigned_images = 0
        for cluster in clusters:
            split = ("test" if assigned_images < n_test else
                     "val" if assigned_images < n_test + n_val else "train")
            split_of.update({image_id: split for image_id in cluster})
            assigned_images += len(cluster)
    return split_of


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img-dir", default="data/raw/images")
    parser.add_argument("--csv", default="data/raw/train.csv")
    parser.add_argument("--mask-dir", default="data/processed/masks")
    parser.add_argument("--multilabel-mask-dir", default="data/processed/multilabel_masks")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.115)
    parser.add_argument("--test-frac", type=float, default=0.115)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fallback-shape", default="256,1600",
                        help="h,w assumed when an image file is missing (Severstal default)")
    parser.add_argument("--duplicate-groups", default=None,
                        help="CSV from audit_dataset.py; keeps near-duplicate images in one split")
    args = parser.parse_args()

    img_dir, mask_dir = Path(args.img_dir), Path(args.mask_dir)
    multilabel_mask_dir, out_dir = Path(args.multilabel_mask_dir), Path(args.out_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    multilabel_mask_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    duplicate_path = (Path(args.duplicate_groups) if args.duplicate_groups
                      else out_dir / "near_duplicate_groups.csv")
    groups_df = None
    if duplicate_path.exists():
        groups_df = pd.read_csv(duplicate_path)
        required_columns = {"image_id", "duplicate_group"}
        if not required_columns.issubset(groups_df.columns):
            raise ValueError(
                f"{duplicate_path} must contain columns {sorted(required_columns)}")
    elif args.duplicate_groups:
        raise FileNotFoundError(f"Duplicate group file not found: {duplicate_path}")
    fallback = tuple(int(v) for v in args.fallback_shape.split(","))

    annotations = load_annotations(Path(args.csv))
    # Include images that have files but no annotations (normal examples).
    on_disk = {p.stem: p.name for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}}
    # Canonical id = filename on disk when present. CSV ids usually include
    # the extension ("xxx.jpg") while disk stems do not - without this
    # normalisation every annotated image would be counted twice.
    def canonical(image_id) -> str:
        return on_disk.get(Path(str(image_id)).stem, str(image_id))

    missing_image_ids = [image_id for image_id in annotations
                         if Path(str(image_id)).stem not in on_disk]
    if missing_image_ids:
        print(f"WARNING: skipping annotations for {len(missing_image_ids)} images not found in {img_dir}")
    annotations = {canonical(k): v for k, v in annotations.items()
                   if Path(str(k)).stem in on_disk}
    image_ids = sorted(set(annotations) | set(on_disk.values()))
    print(f"{len(image_ids)} images ({len(on_disk)} on disk, {len(annotations)} annotated)")

    signatures = {}
    quarantined = []
    image_ids_valid = []
    tile_rows = []
    for image_id in image_ids:
        file_id = on_disk.get(Path(image_id).stem, image_id)
        shape = image_shape(img_dir, file_id, fallback=fallback)
        try:
            class_masks = {
                class_id: decode_rle(annotations.get(str(image_id), {}).get(class_id), shape)
                for class_id in DEFECT_CLASS_IDS
            }
        except (TypeError, ValueError) as exc:
            quarantined.append({"image_id": image_id, "reason": str(exc)})
            continue

        multilabel_mask = np.stack(
            [class_masks[class_id] for class_id in DEFECT_CLASS_IDS], axis=2)
        mask = np.zeros(shape, dtype=np.uint8)
        for class_id in DEFECT_CLASS_IDS:
            mask[class_masks[class_id] > 0] = class_id

        present = sorted(class_id for class_id in DEFECT_CLASS_IDS
                         if class_masks[class_id].any())
        signatures[image_id] = "+".join(str(c) for c in present) if present else "normal"
        stem = Path(image_id).stem
        if not cv2.imwrite(str(mask_dir / f"{stem}.png"), mask):
            raise OSError(f"Could not write legacy mask for {image_id}")
        if not cv2.imwrite(str(multilabel_mask_dir / f"{stem}.png"), multilabel_mask):
            raise OSError(f"Could not write multi-label mask for {image_id}")
        image_ids_valid.append(image_id)
        del class_masks, multilabel_mask, mask

    duplicate_groups = []
    if groups_df is not None:
        valid_by_stem = {Path(image_id).stem: image_id for image_id in image_ids_valid}
        duplicate_group_records = [
            (str(group_id), group["image_id"].astype(str).tolist())
            for group_id, group in groups_df.groupby("duplicate_group", sort=True)
        ]
        conflicting_stems = set()
        for group_id, members in duplicate_group_records:
            valid_members = [valid_by_stem[Path(member).stem] for member in members
                             if Path(member).stem in valid_by_stem]
            if len(valid_members) < 2:
                continue
            group_signatures = {signatures[image_id] for image_id in valid_members}
            if len(group_signatures) > 1:
                reason = (
                    f"Near-duplicate group {group_id} has conflicting class signatures "
                    f"{sorted(group_signatures)}; review annotations before training")
                for image_id in valid_members:
                    quarantined.append({"image_id": image_id, "reason": reason})
                    conflicting_stems.add(Path(image_id).stem)
            else:
                duplicate_groups.append(valid_members)
        if conflicting_stems:
            print(f"WARNING: quarantined {len(conflicting_stems)} images with "
                  "conflicting labels in near-duplicate groups")
    pd.DataFrame(quarantined, columns=["image_id", "reason"]).to_csv(
        out_dir / "quarantined_images.csv", index=False)
    if quarantined:
        print(f"WARNING: quarantined {len(quarantined)} images with invalid RLEs "
              "or conflicting near-duplicate labels")
    image_ids = [image_id for image_id in image_ids_valid
                 if Path(image_id).stem not in {
                     Path(item["image_id"]).stem for item in quarantined
                 }]
    split_of = stratified_split(
        image_ids, signatures, args.val_frac, args.test_frac, args.seed,
        duplicate_groups=duplicate_groups)

    # Reload masks one at a time; retaining every full-resolution mask can
    # exhaust memory on the full steel-strip dataset.
    stats, multilabel_stats = {}, {}
    overlap_pair_pixels = {f"{a}+{b}": 0 for i, a in enumerate(DEFECT_CLASS_IDS)
                           for b in DEFECT_CLASS_IDS[i + 1:]}
    overlap_image_count = 0
    for image_id in image_ids:
        stem = Path(image_id).stem
        mask_path = mask_dir / f"{stem}.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise OSError(f"Could not read generated mask: {mask_path}")
        multilabel_path = multilabel_mask_dir / f"{stem}.png"
        multilabel_mask = cv2.imread(str(multilabel_path), cv2.IMREAD_UNCHANGED)
        if multilabel_mask is None or multilabel_mask.ndim != 3 or multilabel_mask.shape[2] != 4:
            raise OSError(f"Could not read generated four-channel mask: {multilabel_path}")

        split = split_of[image_id]
        split_stats = stats.setdefault(split, {"images": 0, "pixels": np.zeros(5, dtype=np.int64)})
        split_stats["images"] += 1
        split_stats["pixels"] += np.bincount(mask.ravel(), minlength=5)
        multi_stats = multilabel_stats.setdefault(
            split, {"images": 0, "class_pixels": np.zeros(4, dtype=np.int64),
                    "class_images": np.zeros(4, dtype=np.int64), "overlap_pixels": 0})
        multi_stats["images"] += 1
        binary = multilabel_mask > 0
        multi_stats["class_pixels"] += binary.sum(axis=(0, 1))
        multi_stats["class_images"] += binary.any(axis=(0, 1))
        pixel_overlap = binary.sum(axis=2) > 1
        multi_stats["overlap_pixels"] += int(pixel_overlap.sum())
        overlap_image_count += int(pixel_overlap.any())
        for i, class_a in enumerate(DEFECT_CLASS_IDS):
            for j in range(i + 1, len(DEFECT_CLASS_IDS)):
                class_b = DEFECT_CLASS_IDS[j]
                overlap_pair_pixels[f"{class_a}+{class_b}"] += int(
                    (binary[:, :, i] & binary[:, :, j]).sum())

        ys = get_tile_positions(mask.shape[0], args.tile_size, args.tile_size)
        xs = get_tile_positions(mask.shape[1], args.tile_size, args.tile_size)
        for y in ys:
            for x in xs:
                tile_mask = multilabel_mask[y:y + args.tile_size,
                                            x:x + args.tile_size]
                present = [class_id for channel, class_id in enumerate(DEFECT_CLASS_IDS)
                           if np.any(tile_mask[:, :, channel])]
                tile_rows.append({
                    "image_id": on_disk.get(stem, image_id),
                    "split": split, "x": x, "y": y,
                    "has_defect": int(len(present) > 0),
                    "rarest_class": min(present) if present else 0,
                    "present_classes": "+".join(str(c) for c in present),
                    "defect_pixels": int((tile_mask > 0).any(axis=2).sum()),
                })

    split_rows = [{"image_id": on_disk.get(Path(i).stem, i), "split": split_of[i],
                   "signature": signatures[i]} for i in image_ids]
    pd.DataFrame(split_rows).to_csv(out_dir / "splits.csv", index=False)
    pd.DataFrame(tile_rows).to_csv(out_dir / "tiles.csv", index=False)

    stats_out = {}
    for split, s in stats.items():
        total = int(s["pixels"].sum())
        stats_out[split] = {
            "images": s["images"],
            "background_pct": round(100 * float(s["pixels"][0]) / max(total, 1), 2),
            "defect_pct": round(100 * float(s["pixels"][1:].sum()) / max(total, 1), 2),
            "class_pixels": {str(i): int(s["pixels"][i]) for i in range(5)},
        }
    (out_dir / "stats.json").write_text(json.dumps(stats_out, indent=2))
    multilabel_stats_out = {}
    for split, data in multilabel_stats.items():
        multilabel_stats_out[split] = {
            "images": data["images"],
            "class_pixels": {str(class_id): int(data["class_pixels"][i])
                             for i, class_id in enumerate(DEFECT_CLASS_IDS)},
            "positive_images": {str(class_id): int(data["class_images"][i])
                                for i, class_id in enumerate(DEFECT_CLASS_IDS)},
            "overlap_pixels": data["overlap_pixels"],
        }
    multilabel_stats_out["overlap_pixels_by_class_pair"] = overlap_pair_pixels
    multilabel_stats_out["images_with_overlapping_classes"] = overlap_image_count
    (out_dir / "multilabel_stats.json").write_text(
        json.dumps(multilabel_stats_out, indent=2))
    print(f"Legacy masks -> {mask_dir}")
    print(f"Four independent masks -> {multilabel_mask_dir}")
    print(f"Splits/tiles/stats -> {out_dir}/splits.csv, tiles.csv, stats.json, multilabel_stats.json")
    print(json.dumps(stats_out, indent=2))


if __name__ == "__main__":
    main()

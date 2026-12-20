"""Audit the prepared dataset before trusting any metric (deck: 'Freeze + audit').

Checks, per split: image/mask existence and shape agreement, mask values in
0..4, class pixel distribution (a class missing from validation makes its
Dice meaningless), and split leakage (same image in two splits). Exits 1 on
hard errors (missing files, shape mismatches, leakage, bad values).

    python check_data.py
    python check_data.py --img-dir data/raw/images --mask-dir data/processed/masks
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.constants import CLASS_NAMES
from src.models.multilabel import NUM_DEFECT_CHANNELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--img-dir", default="data/raw/images")
    parser.add_argument("--mask-dir", default="data/processed/masks")
    parser.add_argument("--multilabel-mask-dir", default="data/processed/multilabel_masks")
    parser.add_argument("--splits", default="data/processed/splits.csv")
    parser.add_argument("--quarantine", default="data/processed/quarantined_images.csv")
    args = parser.parse_args()

    img_dir, mask_dir = Path(args.img_dir), Path(args.mask_dir)
    multilabel_mask_dir = Path(args.multilabel_mask_dir)
    splits = pd.read_csv(args.splits)
    quarantine_path = Path(args.quarantine)
    quarantined_stems = set()
    if quarantine_path.exists():
        quarantine_df = pd.read_csv(quarantine_path)
        if "image_id" in quarantine_df:
            quarantined_stems = {
                Path(str(value)).stem for value in quarantine_df["image_id"].dropna()
            }
    errors, warnings = [], []
    stem_splits: dict[str, set[str]] = defaultdict(set)
    report = {}
    multilabel_totals = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)
    multilabel_positive_images = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)

    for split, group in splits.groupby("split"):
        counts = np.zeros(5, dtype=np.int64)
        missing = mismatched = bad_values = multilabel_missing = multilabel_mismatched = 0
        multilabel_bad_values = legacy_disagreements = overlap_pixels = 0
        split_multilabel_pixels = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)
        split_multilabel_images = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)
        for image_id in group["image_id"].astype(str):
            stem_splits[Path(image_id).stem].add(split)
            image_path = img_dir / image_id
            mask_path = mask_dir / f"{Path(image_id).stem}.png"
            multilabel_path = multilabel_mask_dir / f"{Path(image_id).stem}.png"
            if not image_path.exists() or not mask_path.exists():
                missing += 1
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                missing += 1
                continue
            if image.shape != mask.shape:
                mismatched += 1
                continue
            if mask.max() > 4:
                bad_values += 1
                continue
            counts += np.bincount(mask.ravel(), minlength=5)
            if not multilabel_path.exists():
                multilabel_missing += 1
                continue
            multilabel = cv2.imread(str(multilabel_path), cv2.IMREAD_UNCHANGED)
            if (multilabel is None or multilabel.shape != (*image.shape, NUM_DEFECT_CHANNELS)):
                multilabel_mismatched += 1
                continue
            if not np.isin(multilabel, (0, 1)).all():
                multilabel_bad_values += 1
                continue
            binary = multilabel.astype(bool)
            overlap = binary.sum(axis=2) > 1
            overlap_pixels += int(overlap.sum())
            for channel, class_id in enumerate(range(1, NUM_DEFECT_CHANNELS + 1)):
                channel_mask = binary[:, :, channel]
                split_multilabel_pixels[channel] += int(channel_mask.sum())
                split_multilabel_images[channel] += int(channel_mask.any())
                disagreement = channel_mask != (mask == class_id)
                legacy_disagreements += int((disagreement & ~overlap).sum())
        multilabel_totals += split_multilabel_pixels
        multilabel_positive_images += split_multilabel_images
        total = counts.sum()
        report[split] = {
            "images": len(group), "missing": missing, "shape_mismatch": mismatched,
            "bad_values": bad_values,
            "class_pct": {CLASS_NAMES[i]: round(100 * float(counts[i]) / max(total, 1), 3)
                          for i in range(5)},
            "multilabel": {
                f"class_{class_id}": {
                    "positive_pixels": int(split_multilabel_pixels[class_id - 1]),
                    "positive_images": int(split_multilabel_images[class_id - 1]),
                }
                for class_id in range(1, NUM_DEFECT_CHANNELS + 1)
            },
            "multilabel_overlap_pixels": overlap_pixels,
        }
        if missing: errors.append(f"{split}: {missing} image/mask files missing")
        if mismatched: errors.append(f"{split}: {mismatched} image/mask shape mismatches")
        if bad_values: errors.append(f"{split}: {bad_values} masks with values outside 0..4")
        if multilabel_missing:
            errors.append(f"{split}: {multilabel_missing} four-channel masks missing")
        if multilabel_mismatched:
            errors.append(f"{split}: {multilabel_mismatched} four-channel masks have invalid shape")
        if multilabel_bad_values:
            errors.append(f"{split}: {multilabel_bad_values} four-channel masks are not binary")
        if legacy_disagreements:
            errors.append(
                f"{split}: {legacy_disagreements} independent-mask pixels disagree "
                "with legacy masks outside class-overlap pixels")
        for cls_id in range(1, 5):
            if counts[cls_id] == 0:
                warnings.append(f"{split}: class '{CLASS_NAMES[cls_id]}' has 0 pixels - "
                                "its Dice/IoU on this split is undefined")

    leaked = {stem: s for stem, s in stem_splits.items() if len(s) > 1}
    if leaked:
        errors.append(f"split leakage: {len(leaked)} images in multiple splits "
                      f"(e.g. {list(leaked)[:3]})")

    orphan_masks = ({p.stem for p in mask_dir.glob("*.png")}
                    - set(stem_splits) - quarantined_stems)
    if orphan_masks:
        warnings.append(f"{len(orphan_masks)} mask files not listed in splits.csv")
    orphan_multilabel_masks = (
        {p.stem for p in multilabel_mask_dir.glob("*.png")}
        - set(stem_splits) - quarantined_stems)
    if orphan_multilabel_masks:
        warnings.append(
            f"{len(orphan_multilabel_masks)} four-channel masks not listed in splits.csv")
    print(f"Quarantined images excluded from splits: {len(quarantined_stems)}")

    for split, info in report.items():
        print(f"[{split}] images={info['images']} missing={info['missing']} "
              f"mismatch={info['shape_mismatch']} bad_values={info['bad_values']}")
        print("   pixel %:", info["class_pct"])
        print("   neutral multilabel support:", info["multilabel"])
        print(f"   multilabel overlap pixels={info['multilabel_overlap_pixels']}; "
              f"legacy disagreements outside overlaps={legacy_disagreements}")
    print("MULTILABEL SUPPORT", {
        f"class_{class_id}": {
            "positive_pixels": int(multilabel_totals[class_id - 1]),
            "positive_images": int(multilabel_positive_images[class_id - 1]),
        }
        for class_id in range(1, NUM_DEFECT_CHANNELS + 1)
    })
    for warning in warnings:
        print("WARNING:", warning)
    for error in errors:
        print("ERROR:", error)
    print("AUDIT", "FAILED" if errors else "PASSED")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()

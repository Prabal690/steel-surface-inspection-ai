"""Calibrate one decision threshold per defect class on the VALIDATION split.

The deck's 'Class-calibrated U-Net++' idea: a single global 0.5 threshold is
rarely optimal per class - rare classes (edge crack) usually need a lower
threshold, noisy ones (scale) a higher one. For each class we sweep a grid
over the validation probability maps and keep the threshold maximising that
class's Dice, independently of the other classes.

    python calibrate_thresholds.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth
    python calibrate_thresholds.py --checkpoint checkpoints/best.pth --limit 200

Writes outputs/calibration/thresholds.json. Use it via:
    python predict.py  --thresholds outputs/calibration/thresholds.json ...
    python validate.py --thresholds outputs/calibration/thresholds.json ...
NEVER calibrate on the test split (that would burn the held-out set).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, resolve_path
from src.constants import CLASS_NAMES, DEFECT_CLASS_IDS
from src.dataset import read_mask
from src.inference import SteelSegmenter


def dice_at_thresholds(sorted_probs_desc: np.ndarray, sorted_gt_desc: np.ndarray,
                       total_pos: int, thresholds: np.ndarray) -> np.ndarray:
    """Dice for each threshold from descending-sorted candidate pixels.

    Candidate pixels are the union of ground-truth positives and pixels with
    prob >= the smallest grid value, so counts are exact for every grid
    threshold without holding full probability maps in memory.
    """
    if sorted_probs_desc.size == 0 or total_pos == 0:
        return np.zeros_like(thresholds, dtype=np.float64)
    cum_tp = np.cumsum(sorted_gt_desc)
    # number of candidates with prob >= t, via the ascending sort
    ascending = sorted_probs_desc[::-1]
    k = ascending.size - np.searchsorted(ascending, thresholds, side="left")
    tp = np.where(k > 0, cum_tp[np.clip(k - 1, 0, cum_tp.size - 1)], 0.0)
    fp = k - tp
    fn = total_pos - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val"],
                        help="test is intentionally not offered")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="outputs/calibration/thresholds.json")
    parser.add_argument("--grid-min", type=float, default=0.05)
    parser.add_argument("--grid-max", type=float, default=0.95)
    parser.add_argument("--grid-step", type=float, default=0.05)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="flip-TTA on/off (default: checkpoint config)")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    segmenter = SteelSegmenter(checkpoint_path=checkpoint,
                               tile_size=args.tile_size, stride=args.stride)
    data_cfg = segmenter.config.get("data", {})
    img_dir = resolve_path(data_cfg.get("img_dir", "data/raw/images"))
    mask_dir = resolve_path(data_cfg.get("mask_dir", "data/processed/masks"))
    splits_csv = resolve_path(data_cfg.get("splits_csv", "data/processed/splits.csv"))
    splits = pd.read_csv(splits_csv)
    ids = splits[splits["split"] == args.split]["image_id"].astype(str).tolist()
    if args.limit:
        ids = ids[:args.limit]
    print(f"Calibrating on {len(ids)} {args.split} images (tile={args.tile_size}, "
          f"stride={args.stride}, clahe={segmenter.use_clahe})")

    grid = np.round(np.arange(args.grid_min, args.grid_max + 1e-9, args.grid_step), 4)
    candidates = {c: {"probs": [], "gt": []} for c in DEFECT_CLASS_IDS}
    support = {c: 0 for c in DEFECT_CLASS_IDS}
    for i, image_id in enumerate(ids):
        image_path, mask_path = img_dir / image_id, mask_dir / f"{Path(image_id).stem}.png"
        if not image_path.exists() or not mask_path.exists():
            continue
        result = segmenter.predict_path(image_path, threshold=0.0, min_area=1,
                                        tta=args.tta, morphology=False)
        prob_map, truth = result["prob_map"], read_mask(mask_path)
        for cls_id in DEFECT_CLASS_IDS:
            gt_pos = truth == cls_id
            support[cls_id] += int(gt_pos.sum())
            cand = gt_pos | (prob_map[:, :, cls_id] >= args.grid_min)
            if cand.any():
                candidates[cls_id]["probs"].append(prob_map[:, :, cls_id][cand])
                candidates[cls_id]["gt"].append(gt_pos[cand].astype(np.int64))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ids)} ...")

    thresholds, per_class = {}, {}
    for cls_id in DEFECT_CLASS_IDS:
        name = CLASS_NAMES[cls_id]
        if support[cls_id] == 0:
            print(f"{name}: no {args.split} pixels - keeping 0.5")
            thresholds[str(cls_id)] = 0.5
            per_class[name] = {"best_threshold": 0.5, "best_dice": None,
                               "dice_at_0.5": None, "support_pixels": 0}
            continue
        probs = np.concatenate(candidates[cls_id]["probs"]) if candidates[cls_id]["probs"] \
            else np.array([], dtype=np.float32)
        gt = np.concatenate(candidates[cls_id]["gt"]) if candidates[cls_id]["gt"] \
            else np.array([], dtype=np.int64)
        order = np.argsort(-probs)
        dices = dice_at_thresholds(probs[order], gt[order], int(gt.sum()), grid)
        dice_05 = float(dice_at_thresholds(probs[order], gt[order], int(gt.sum()),
                                           np.array([0.5]))[0])
        best_idx = int(np.argmax(dices))
        thresholds[str(cls_id)] = float(grid[best_idx])
        per_class[name] = {
            "best_threshold": float(grid[best_idx]),
            "best_dice": float(dices[best_idx]),
            "dice_at_0.5": dice_05,
            "support_pixels": support[cls_id],
        }
        print(f"{name:12s} best thr={grid[best_idx]:.2f} dice={dices[best_idx]:.4f} "
              f"(at 0.5: {dice_05:.4f})")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thresholds": thresholds, "per_class": per_class,
        "checkpoint": str(checkpoint), "split": args.split, "n_images": len(ids),
        "grid": {"min": args.grid_min, "max": args.grid_max, "step": args.grid_step},
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()

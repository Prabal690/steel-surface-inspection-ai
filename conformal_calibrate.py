"""Conformal Risk Control calibration (Shen & Liu, arXiv:2504.17721).

Chooses one threshold per defect class so the EXPECTED per-image risk on
unseen data is controlled at your target level alpha, with the finite-sample
CRC correction (Angelopoulos et al.):

    risk = fdr  ->  fires false alarms <= alpha of predicted pixels (precision side)
    risk = fnr  ->  misses <= alpha of true defect pixels   (recall/safety side)

    python conformal_calibrate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth --risk fnr --alpha 0.15
    python conformal_calibrate.py --checkpoint checkpoints/best.pth --risk fdr --alpha 0.20 --alpha-class 4=0.10

Writes outputs/conformal/thresholds_crc.json (same "thresholds" format as
calibrate_thresholds.py, plus the full risk curves). Use it anywhere
--thresholds is accepted. NEVER calibrate on test, and keep the calibration
images disjoint from the ones used to select the checkpoint.

Guarantee reminder: marginal over the deployment distribution and only
under exchangeability (same grade/lighting/camera). Recalibrate per plant
domain; monitor drift via mean prediction-set size on live images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, resolve_path
from src.conformal import corrected_risk, per_image_losses, select_threshold_crc
from src.constants import CLASS_NAMES, DEFECT_CLASS_IDS
from src.dataset import read_mask
from src.inference import SteelSegmenter


def parse_class_alphas(items: list[str] | None) -> dict[int, float]:
    out = {}
    for item in items or []:
        cls_id, _, alpha = item.partition("=")
        out[int(cls_id)] = float(alpha)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--risk", choices=["fdr", "fnr"], default="fnr",
                        help="fnr = control missed-defect share (safety), "
                             "fdr = control false-alarm share (line-stop avoidance)")
    parser.add_argument("--alpha", type=float, default=0.15,
                        help="target expected risk level for all classes")
    parser.add_argument("--alpha-class", action="append", default=None,
                        metavar="CLASS=ALPHA",
                        help="per-class alpha override, repeatable, e.g. 4=0.10")
    parser.add_argument("--split", default="val", choices=["train", "val"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="outputs/conformal/thresholds_crc.json")
    parser.add_argument("--grid-min", type=float, default=0.05)
    parser.add_argument("--grid-max", type=float, default=0.95)
    parser.add_argument("--grid-step", type=float, default=0.05)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    class_alphas = dict(parse_class_alphas(args.alpha_class))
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
    print(f"CRC calibrating risk={args.risk} alpha={args.alpha} overrides={class_alphas} "
          f"on {len(ids)} {args.split} images")

    grid = np.round(np.arange(args.grid_min, args.grid_max + 1e-9, args.grid_step), 4)
    # Per class: stack per-image loss curves (nan rows excluded for fnr).
    losses = {c: {args.risk: [], "set_size": []} for c in DEFECT_CLASS_IDS}
    for i, image_id in enumerate(ids):
        image_path, mask_path = img_dir / image_id, mask_dir / f"{Path(image_id).stem}.png"
        if not image_path.exists() or not mask_path.exists():
            continue
        result = segmenter.predict_path(image_path, threshold=0.0, min_area=1,
                                        tta=args.tta, morphology=False)
        prob_map, truth = result["prob_map"], read_mask(mask_path)
        for cls_id in DEFECT_CLASS_IDS:
            out = per_image_losses(prob_map[:, :, cls_id], truth == cls_id,
                                   grid, args.grid_min)
            losses[cls_id][args.risk].append(out[args.risk])
            losses[cls_id]["set_size"].append(out["set_size"])
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ids)} ...")

    thresholds, per_class = {}, {}
    for cls_id in DEFECT_CLASS_IDS:
        name = CLASS_NAMES[cls_id]
        alpha = class_alphas.get(cls_id, args.alpha)
        risk_arr = np.array(losses[cls_id][args.risk], dtype=np.float64) \
            if losses[cls_id][args.risk] else np.zeros((0, len(grid)))
        set_arr = np.array(losses[cls_id]["set_size"], dtype=np.float64) \
            if losses[cls_id]["set_size"] else np.zeros((0, len(grid)))
        valid = ~np.isnan(risk_arr[:, 0]) if risk_arr.size else np.array([], dtype=bool)
        n = int(valid.sum()) if args.risk == "fnr" else int(risk_arr.shape[0])
        if n == 0:
            print(f"{name}: no usable calibration images - keeping threshold 0.5")
            thresholds[str(cls_id)] = 0.5
            per_class[name] = {"alpha": alpha, "threshold": 0.5, "n_calibration": 0,
                               "guarantee_met_on_calibration": False,
                               "note": "no calibration images for this class/risk"}
            continue
        emp_risk = np.nanmean(risk_arr[valid] if args.risk == "fnr" else risk_arr, axis=0)
        selection = select_threshold_crc(emp_risk, grid, alpha, n)
        corr = corrected_risk(emp_risk, n)
        thr_idx = int(np.where(grid == selection["threshold"])[0][0])
        mean_set_size = float(set_arr[:, thr_idx].mean()) if set_arr.size else 0.0
        thresholds[str(cls_id)] = selection["threshold"]
        per_class[name] = {
            "alpha": alpha, "threshold": selection["threshold"],
            "n_calibration": n,
            "empirical_risk_at_threshold": selection["empirical_risk_at_threshold"],
            "corrected_risk_at_threshold": selection["corrected_risk_at_threshold"],
            "guarantee_met_on_calibration": selection["guarantee_met_on_calibration"],
            "mean_prediction_set_size_px": mean_set_size,
            "risk_curve": {
                "thresholds": [float(t) for t in grid],
                "empirical_risk": [float(x) for x in emp_risk],
                "corrected_risk": [float(x) for x in corr],
            },
        }
        flag = "OK" if selection["guarantee_met_on_calibration"] else "NOT MET (see risk curve)"
        print(f"{name:12s} alpha={alpha:.2f} thr={selection['threshold']:.2f} "
              f"emp={selection['empirical_risk_at_threshold']:.4f} "
              f"corr={selection['corrected_risk_at_threshold']:.4f} [{flag}] "
              f"set~{mean_set_size:.0f}px n={n}")

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": "conformal_risk_control",
        "risk": args.risk, "alpha": args.alpha, "alpha_overrides": class_alphas,
        "thresholds": thresholds, "per_class": per_class,
        "checkpoint": str(checkpoint), "split": args.split, "n_images": len(ids),
        "grid": {"min": args.grid_min, "max": args.grid_max, "step": args.grid_step},
        "note": "Guarantee: E[risk] <= alpha under exchangeability (same deployment "
                "distribution as calibration). Marginal, not per-image.",
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()

"""Step 3 - locked evaluation of a checkpoint on a full-image split.

Uses overlap inference on whole images (not tiles) and reports per-class
Dice/IoU + Mean Defect Dice, e.g. on the 994-image validation split or the
998-image held-out test split (evaluate on test ONCE, after freezing).

    python validate.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth
    python validate.py --checkpoint checkpoints/best.pth --split test --save-qc 12
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, resolve_path
from src.dataset import read_grayscale, read_mask
from src.inference import SteelSegmenter
from src.metrics import MetricsAccumulator, boundary_f1
from src.utils import load_thresholds_file
from src.visualize import save_qc_figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="evaluate only N images (debug)")
    parser.add_argument("--save-qc", type=int, default=8, help="save this many overlay figures")
    parser.add_argument("--out", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds", default=None,
                        help="per-class thresholds JSON from calibrate_thresholds.py")
    parser.add_argument("--crc-thresholds", default=None,
                        help="Conformal Risk Control thresholds JSON (conformal_calibrate.py); "
                             "takes precedence over --thresholds")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="flip-TTA on/off (default: checkpoint config)")
    parser.add_argument("--no-boundary-f1", action="store_true",
                        help="skip the (slow-ish) boundary F1 computation")
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--tile-size", type=int, default=256)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    segmenter = SteelSegmenter(checkpoint_path=checkpoint,
                               tile_size=args.tile_size, stride=args.stride)
    cfg = segmenter.config
    data_cfg = cfg.get("data", {})
    img_dir = resolve_path(data_cfg.get("img_dir", "data/raw/images"))
    mask_dir = resolve_path(data_cfg.get("mask_dir", "data/processed/masks"))
    splits_csv = resolve_path(data_cfg.get("splits_csv", "data/processed/splits.csv"))
    if not splits_csv.exists():
        raise FileNotFoundError(f"{splits_csv} not found. Run prepare_data.py first.")
    ids = pd.read_csv(splits_csv)
    ids = ids[ids["split"] == args.split]["image_id"].astype(str).tolist()
    if args.limit:
        ids = ids[:args.limit]
    print(f"Evaluating {len(ids)} {args.split} images with overlap inference "
          f"(tile={args.tile_size}, stride={args.stride}, clahe={segmenter.use_clahe})")

    out_dir = Path(args.out) if args.out else (
        PROJECT_ROOT / "outputs" / "validation" / f"{checkpoint.parent.name}_{args.split}")
    if args.crc_thresholds:
        threshold = load_thresholds_file(args.crc_thresholds)
        print(f"Using Conformal Risk Control thresholds: {threshold}")
    elif args.thresholds:
        threshold = load_thresholds_file(args.thresholds)
    else:
        threshold = args.threshold
    qc_dir = out_dir / "qc"
    metrics = MetricsAccumulator()
    latencies, boundary_scores = [], []
    for i, image_id in enumerate(ids):
        image_path = img_dir / image_id
        mask_path = mask_dir / f"{Path(image_id).stem}.png"
        if not image_path.exists() or not mask_path.exists():
            print(f"  skipping missing {image_id}")
            continue
        result = segmenter.predict_path(image_path, threshold=threshold, tta=args.tta)
        latencies.append(result["latency_ms"])
        truth = read_mask(mask_path)
        metrics.update(result["mask"], truth)
        if not args.no_boundary_f1:
            boundary_scores.append(boundary_f1(result["mask"], truth)["mean_boundary_f1"])
        if i < args.save_qc:
            try:
                qc_dir.mkdir(parents=True, exist_ok=True)
                save_qc_figure(read_grayscale(image_path), truth, result["mask"],
                               qc_dir / f"{Path(image_id).stem}.png", title=image_id)
            except Exception as exc:  # QC plots must never kill an evaluation
                print(f"  WARNING: QC figure saving failed: {exc}")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(ids)} ...")

    report = metrics.compute()
    report.update({
        "checkpoint": str(checkpoint), "split": args.split, "n_images": len(ids),
        "threshold": threshold, "tile_size": args.tile_size, "stride": args.stride,
        "mean_boundary_f1_defect": (float(sum(boundary_scores) / len(boundary_scores))
                                    if boundary_scores else None),
        "mean_latency_ms_per_image": float(sum(latencies) / max(len(latencies), 1)),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ["mean_defect_dice", "mean_defect_iou", "pixel_accuracy",
                       "mean_latency_ms_per_image"]}, indent=2))
    print("Per-class:", {k: round(v["dice"], 4) for k, v in report["per_class"].items()})
    print(f"Saved -> {out_dir / 'metrics.json'} (QC overlays in {qc_dir})")


if __name__ == "__main__":
    main()

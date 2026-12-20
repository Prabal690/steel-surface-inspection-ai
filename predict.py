"""CLI inference: image(s) -> mask + overlay + defect evidence (JSON).

    python predict.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth ^
        --input data/raw/images/xxx.jpg --out outputs/predictions
    python predict.py --checkpoint checkpoints/best.pth --input path/to/folder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.inference import SteelSegmenter
from src.utils import load_thresholds_file
from src.visualize import colorize_mask, draw_detections, overlay_mask


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in input_path.iterdir() if p.suffix.lower() in exts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="image file or folder of images")
    parser.add_argument("--out", default="outputs/predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=None)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--no-clahe", action="store_true",
                        help="override checkpoint preprocessing (audit carefully!)")
    parser.add_argument("--thresholds", default=None,
                        help="per-class thresholds JSON from calibrate_thresholds.py")
    parser.add_argument("--crc-thresholds", default=None,
                        help="Conformal Risk Control thresholds JSON (conformal_calibrate.py); "
                             "takes precedence over --thresholds")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="horizontal-flip TTA (default: checkpoint config)")
    parser.add_argument("--morphology", action=argparse.BooleanOptionalAction, default=None,
                        help="3x3 closing in clean_mask (default: checkpoint config)")
    parser.add_argument("--save-uncertainty", action="store_true",
                        help="also save the per-pixel uncertainty map per image")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Train first: python train.py")
    images = collect_images(Path(args.input))
    if not images:
        raise ValueError(f"No images found at {args.input}")
    out_dir = Path(args.out)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    segmenter = SteelSegmenter(checkpoint_path=checkpoint,
                               tile_size=args.tile_size, stride=args.stride)
    if args.crc_thresholds:
        threshold = load_thresholds_file(args.crc_thresholds)
        print(f"Using Conformal Risk Control thresholds from {args.crc_thresholds}: {threshold}")
    elif args.thresholds:
        threshold = load_thresholds_file(args.thresholds)
    else:
        threshold = args.threshold
    if args.save_uncertainty:
        (out_dir / "uncertainty").mkdir(parents=True, exist_ok=True)
    report = []
    for image_path in images:
        result = segmenter.predict_path(
            image_path, threshold=threshold, min_area=args.min_area,
            use_clahe=False if args.no_clahe else None,
            tta=args.tta, morphology=args.morphology)
        stem = image_path.stem
        cv2.imwrite(str(out_dir / "masks" / f"{stem}_mask.png"),
                    cv2.cvtColor(colorize_mask(result["mask"]), cv2.COLOR_RGB2BGR))
        annotated = draw_detections(overlay_mask(result["image_gray"], result["mask"]),
                                    result["detections"])
        cv2.imwrite(str(out_dir / "overlays" / f"{stem}_overlay.png"),
                    cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
        if args.save_uncertainty:
            cv2.imwrite(str(out_dir / "uncertainty" / f"{stem}_uncertainty.png"),
                        (result["uncertainty"] * 255).astype("uint8"))
        entry = {
            "image_id": image_path.name,
            "latency_ms": round(result["latency_ms"], 1),
            "mean_uncertainty": round(result["mean_uncertainty"], 4),
            "summary": result["summary"],
            "detections": [d.to_dict() for d in result["detections"]],
        }
        report.append(entry)
        print(f"{image_path.name}: {entry['summary']['total_defects']} defect(s) "
              f"{entry['summary']['classes_found']} ({entry['latency_ms']} ms)")
    (out_dir / "detections.json").write_text(json.dumps(report, indent=2))
    print(f"Results -> {out_dir} (masks/, overlays/, detections.json)")


if __name__ == "__main__":
    main()

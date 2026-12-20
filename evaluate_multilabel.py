"""Evaluate a four-channel checkpoint over complete steel-strip images."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.dataset import image_to_3ch, read_grayscale
from src.models import build_multilabel_model
from src.multilabel_metrics import MultiLabelMetricsAccumulator
from src.tiling import extract_rect_tile, iter_tile_positions, weight_window
from src.transforms import apply_clahe
from src.utils import get_device, load_checkpoint

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.inference_mode()
def predict_image(model, image: np.ndarray, *, device: str,
                  tile_size: int | tuple[int, int],
                  stride: int | tuple[int, int], use_clahe: bool, batch_size: int,
                  channels_last: bool, normalize_imagenet: bool,
                  image_mean=IMAGENET_MEAN.view(3).tolist(),
                  image_std=IMAGENET_STD.view(3).tolist()) -> np.ndarray:
    if use_clahe:
        image = apply_clahe(image)
    height, width = image.shape
    if isinstance(tile_size, int):
        tile_shape = (tile_size, tile_size)
    else:
        tile_shape = (int(tile_size[0]), int(tile_size[1]))
    tile_height, tile_width = tile_shape
    canvas = np.zeros((height, width, 4), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    window = weight_window(tile_shape)
    positions = iter_tile_positions(height, width, tile_shape, stride)
    mean = torch.as_tensor(image_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.as_tensor(image_std, dtype=torch.float32).view(1, 3, 1, 1)

    for offset in range(0, len(positions), batch_size):
        batch_positions = positions[offset:offset + batch_size]
        batch = []
        for y, x in batch_positions:
            tile = extract_rect_tile(image, y, x, tile_shape, pad_value=0)
            tile = image_to_3ch(tile)
            batch.append(tile.transpose(2, 0, 1))
        tensor = torch.from_numpy(np.ascontiguousarray(np.stack(batch))).float().div_(255.0)
        if normalize_imagenet:
            tensor.sub_(mean).div_(std)
        if channels_last:
            tensor = tensor.to(device, non_blocking=True,
                               memory_format=torch.channels_last)
        else:
            tensor = tensor.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            logits = model(tensor)
            probabilities = torch.sigmoid(logits.float()).cpu().numpy()

        for probs, (y, x) in zip(probabilities, batch_positions):
            probs = probs.transpose(1, 2, 0)
            y2, x2 = min(y + tile_height, height), min(x + tile_width, width)
            crop_h, crop_w = y2 - y, x2 - x
            win = window[:crop_h, :crop_w]
            canvas[y:y2, x:x2] += probs[:crop_h, :crop_w] * win[..., None]
            weights[y:y2, x:x2] += win
    return canvas / np.maximum(weights, 1e-6)[..., None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--output")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--probability-dir")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold must be between 0 and 1")
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("--max-images must be positive")

    checkpoint_path = resolve_path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path)
    model_id = checkpoint.get("model_id")
    if not model_id:
        raise ValueError("Checkpoint does not contain a four-channel model_id")
    config = checkpoint.get("config") or load_config()
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    if model_cfg.get("id") != model_id:
        raise ValueError("Checkpoint model_id does not match its saved model configuration")

    device = get_device()
    model = build_multilabel_model(
        model_id, encoder_weights=None,
        gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", True)))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    channels_last = device == "cuda" and bool(train_cfg.get("channels_last", True))
    model = model.to(device).eval()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    data_cfg = config["data"]
    split_path = resolve_path(data_cfg.get("splits_csv", "data/processed/splits.csv"))
    splits = pd.read_csv(split_path)
    image_ids = splits.loc[splits["split"] == args.split, "image_id"].astype(str).tolist()
    selection_manifest = data_cfg.get("selection_manifest")
    if args.split == "val" and selection_manifest:
        manifest_path = resolve_path(selection_manifest)
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Validation selection manifest not found: {manifest_path}")
        selected_ids = set(json.loads(
            manifest_path.read_text(encoding="utf-8"))["validation"]["image_ids"])
        image_ids = [image_id for image_id in image_ids if image_id in selected_ids]
    if args.max_images is not None:
        image_ids = image_ids[:args.max_images]
    if not image_ids:
        raise ValueError(f"No images found for split={args.split!r} in {split_path}")

    image_dir = resolve_path(data_cfg["img_dir"])
    mask_dir = resolve_path(data_cfg["multilabel_mask_dir"])
    tile_value = data_cfg.get("tile_shape", data_cfg.get("tile_size", 256))
    if isinstance(tile_value, int):
        tile_shape = (tile_value, tile_value)
    else:
        tile_shape = (int(tile_value[0]), int(tile_value[1]))
    inference_cfg = config.get("inference", {})
    stride_value = inference_cfg.get("stride", (192, 192))
    if isinstance(stride_value, int):
        stride = (stride_value, stride_value)
    else:
        stride = (int(stride_value[0]), int(stride_value[1]))
    if min(stride) < 1 or stride[0] > tile_shape[0] or stride[1] > tile_shape[1]:
        raise ValueError(
            f"Inference stride {stride} must be positive and no larger than tile_shape={tile_shape}")
    metrics = MultiLabelMetricsAccumulator(
        threshold=args.threshold, device="cpu", image_metrics=True)
    latencies = []
    start = time.perf_counter()
    output = (resolve_path(args.output) if args.output else
              PROJECT_ROOT / "outputs" / "evaluation" /
              f"multilabel_{model_id}_{args.split}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    probability_dir = None
    if args.save_probabilities:
        probability_dir = (resolve_path(args.probability_dir)
                           if args.probability_dir else output.parent / "probabilities")
        probability_dir.parent.mkdir(parents=True, exist_ok=True)
        first_image = read_grayscale(image_dir / image_ids[0])
        expected_bytes = len(image_ids) * first_image.shape[0] * first_image.shape[1] * 4 * 2
        free_bytes = shutil.disk_usage(probability_dir.parent).free
        if free_bytes < expected_bytes:
            raise OSError(
                f"Probability maps need approximately {expected_bytes / 1024 ** 3:.2f} GiB; "
                f"only {free_bytes / 1024 ** 3:.2f} GiB is free")
        probability_dir.mkdir(parents=True, exist_ok=True)
    saved_probability_ids = []
    for image_id in image_ids:
        image_path = image_dir / image_id
        image = read_grayscale(image_path)
        mask_path = mask_dir / f"{Path(image_id).stem}.png"
        target = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if target is None or target.ndim != 3 or target.shape[2] != 4:
            raise ValueError(f"Expected a readable four-channel mask: {mask_path}")
        if target.shape[:2] != image.shape:
            raise ValueError(
                f"Image/mask size mismatch for {image_id}: {image.shape} vs {target.shape}")

        image_start = time.perf_counter()
        probabilities = predict_image(
            model, image, device=device, tile_size=tile_shape, stride=stride,
            use_clahe=bool(data_cfg.get("use_clahe", True)),
            batch_size=args.batch_size, channels_last=channels_last,
            normalize_imagenet=bool(data_cfg.get("normalize_imagenet", True)),
            image_mean=data_cfg.get("image_mean", (0.485, 0.456, 0.406)),
            image_std=data_cfg.get("image_std", (0.229, 0.224, 0.225)))
        if probability_dir is not None:
            probability_path = probability_dir / f"{Path(image_id).stem}.npy"
            temporary_path = probability_path.with_name(probability_path.name + ".tmp")
            with temporary_path.open("wb") as stream:
                np.save(stream, probabilities.astype(np.float16), allow_pickle=False)
            os.replace(temporary_path, probability_path)
            saved_probability_ids.append(image_id)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - image_start)
        probs_tensor = torch.from_numpy(probabilities).permute(2, 0, 1).unsqueeze(0)
        target_tensor = torch.from_numpy((target > 0).astype(np.float32)) \
            .permute(2, 0, 1).unsqueeze(0)
        metrics.update_probabilities(probs_tensor, target_tensor, [image_id])
        print(f"[{len(latencies)}/{len(image_ids)}] {image_id} "
              f"{latencies[-1]:.2f}s")

    report = {
        "model_id": model_id,
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "image_count": len(image_ids),
        "image_ids": image_ids,
        "class_order": [f"class_{class_id}" for class_id in range(1, 5)],
        "image_dimensions": list(image.shape),
        "threshold": args.threshold,
        "tile_shape": list(tile_shape),
        "overlap_stride": stride,
        "batch_size": args.batch_size,
        "device": device,
        "elapsed_seconds": time.perf_counter() - start,
        "mean_seconds_per_image": float(np.mean(latencies)),
        "p95_seconds_per_image": float(np.quantile(latencies, 0.95)),
        "metrics": metrics.compute(),
        "probability_maps_dir": str(probability_dir) if probability_dir else None,
        "probability_map_image_ids": saved_probability_ids,
        "test_split_used": args.split == "test",
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), "metrics": report["metrics"]}, indent=2))


if __name__ == "__main__":
    main()

"""Overlap (sliding-window) inference for full-size steel-strip images.

Pipeline: grayscale -> optional CLAHE -> 256x256 tiles at stride 192 ->
per-tile softmax -> centre-weighted blending -> mask + detections.
CLAHE on/off is read from the checkpoint config by default, so inference
always matches what the checkpoint was trained with.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.constants import DEFAULT_INFERENCE_STRIDE, DEFAULT_TILE_SIZE, NUM_CLASSES
from src.dataset import image_to_3ch, read_grayscale
from src.postprocess import apply_thresholds, clean_mask, extract_detections, summarize_detections
from src.tiling import extract_tile, iter_tile_positions, weight_window
from src.transforms import apply_clahe
from src.utils import build_model_from_checkpoint, load_checkpoint


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = image[:, :, :3]
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


class SteelSegmenter:
    def __init__(self, checkpoint_path=None, model=None, config: dict | None = None,
                 device: str | None = None, tile_size: int = DEFAULT_TILE_SIZE,
                 stride: int = DEFAULT_INFERENCE_STRIDE):
        from src.utils import get_device
        self.device = device or get_device()
        self.tile_size = tile_size
        self.stride = stride
        self.config = config or {}
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else None

        if model is not None:
            self.model = model.to(self.device).eval()
        elif checkpoint_path:
            ckpt = load_checkpoint(checkpoint_path)
            self.model, ckpt_cfg = build_model_from_checkpoint(ckpt, device=self.device)
            # Checkpoint config wins unless the caller overrode values.
            merged = dict(ckpt_cfg)
            merged.update(self.config)
            self.config = merged
        else:
            raise ValueError("SteelSegmenter needs a checkpoint_path or a model.")

        data_cfg = self.config.get("data", {})
        inf_cfg = self.config.get("inference", {})
        # Default to the checkpoint's training preprocessing.
        self.use_clahe = data_cfg.get("use_clahe", self.config.get("use_clahe", True))
        self.tta_default = bool(inf_cfg.get("tta", False))
        self.morphology_default = bool(inf_cfg.get("morphology", False))

    # -- single tile -------------------------------------------------------
    @torch.no_grad()
    def _predict_tile_probs(self, tile_gray: np.ndarray, tta: bool = False) -> np.ndarray:
        probs = self._predict_tile_probs_single(tile_gray)
        if tta:
            # Horizontal-flip TTA: average the flipped prediction back.
            flipped = self._predict_tile_probs_single(np.ascontiguousarray(tile_gray[:, ::-1]))
            probs = 0.5 * (probs + flipped[:, ::-1])
        return probs

    @torch.no_grad()
    def _predict_tile_probs_single(self, tile_gray: np.ndarray) -> np.ndarray:
        image = image_to_3ch(tile_gray)
        tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)
        use_amp = self.device == "cuda"
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = self.model(tensor)
            if isinstance(logits, tuple):      # deep supervision: take main head
                logits = logits[0]
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        return probs.transpose(1, 2, 0).astype(np.float32)  # h,w,C

    # -- full image --------------------------------------------------------
    def predict_array(self, image: np.ndarray, threshold: float | dict = 0.5,
                      min_area: int | None = None, use_clahe: bool | None = None,
                      tta: bool | None = None, morphology: bool | None = None) -> dict:
        if min_area is None:
            min_area = self.config.get("inference", {}).get("min_area", 32)
        if tta is None:
            tta = self.tta_default
        if morphology is None:
            morphology = self.morphology_default
        gray = to_grayscale(np.asarray(image))
        gray_raw = gray  # unprocessed copy, used for attribute polarity/saliency
        if use_clahe is None:
            use_clahe = self.use_clahe
        if use_clahe:
            gray = apply_clahe(gray)

        height, width = gray.shape
        canvas = np.zeros((height, width, NUM_CLASSES), dtype=np.float32)
        weights = np.zeros((height, width), dtype=np.float32)
        window = weight_window(self.tile_size)

        start = time.time()
        for (y, x) in iter_tile_positions(height, width, self.tile_size, self.stride):
            tile = extract_tile(gray, y, x, self.tile_size, pad_value=0)
            probs = self._predict_tile_probs(tile, tta=bool(tta))
            th, tw = probs.shape[:2]
            y2, x2 = min(y + th, height), min(x + tw, width)
            win = window[:y2 - y, :x2 - x]
            canvas[y:y2, x:x2] += probs[:y2 - y, :x2 - x] * win[..., None]
            weights[y:y2, x:x2] += win
        prob_map = canvas / np.maximum(weights, 1e-6)[..., None]

        mask = apply_thresholds(prob_map, thresholds=threshold)
        mask = clean_mask(mask, min_area=int(min_area), morphology=bool(morphology))
        detections = extract_detections(prob_map, mask, min_area=int(min_area),
                                        image=gray_raw)
        # Normalised per-pixel entropy (0 = certain, 1 = maximally unsure):
        # feed this to the operator UI to highlight regions needing review.
        clipped = np.clip(prob_map, 1e-8, 1.0)
        uncertainty = (-(clipped * np.log(clipped)).sum(axis=2) / np.log(NUM_CLASSES)
                       ).astype(np.float32)
        return {
            "mask": mask,
            "prob_map": prob_map,
            "uncertainty": uncertainty,
            "mean_uncertainty": float(uncertainty.mean()),
            "detections": detections,
            "summary": summarize_detections(detections),
            "image_gray": gray,
            "latency_ms": (time.time() - start) * 1000.0,
        }

    def predict_path(self, image_path, **kwargs) -> dict:
        image = read_grayscale(image_path)
        result = self.predict_array(image, **kwargs)
        result["image_path"] = str(image_path)
        result["image_id"] = Path(image_path).name
        return result

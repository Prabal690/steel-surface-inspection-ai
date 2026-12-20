"""Colour masks, image overlays, annotated detections and QC figures."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.constants import CLASS_COLORS_RGB, CLASS_LABELS


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """(h,w) class-id mask -> (h,w,3) uint8 RGB image (black background)."""
    coloured = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls_id, colour in CLASS_COLORS_RGB.items():
        if cls_id == 0:
            continue
        coloured[mask == cls_id] = colour
    return coloured


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.stack([image] * 3, axis=2)
    return image


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a colourised mask over the original image. Returns RGB uint8."""
    base = to_rgb(image).astype(np.float32)
    coloured = colorize_mask(mask).astype(np.float32)
    blended = base * (1 - alpha) + coloured * alpha
    # Keep defect pixels vivid even where the steel is bright.
    defect = (mask > 0)[..., None]
    blended = np.where(defect, np.maximum(blended, coloured * 0.9 + base * 0.1), blended)
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_detections(image_rgb: np.ndarray, detections) -> np.ndarray:
    """Draw bbox + 'class confidence' label per detection (detections are
    objects from src/postprocess.py or plain dicts with the same keys)."""
    canvas = to_rgb(image_rgb).copy()
    for det in detections:
        d = det.to_dict() if hasattr(det, "to_dict") else dict(det)
        cls_id = int(d["class_id"])
        colour = CLASS_COLORS_RGB.get(cls_id, (255, 255, 255))
        x, y = int(d["bbox_x"]), int(d["bbox_y"])
        w, h = int(d["bbox_width"]), int(d["bbox_height"])
        cv2.rectangle(canvas, (x, y), (x + w, y + h), colour, 2)
        label = f"{CLASS_LABELS.get(cls_id, d.get('class_name', cls_id))} {d['mean_confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = max(y - 4, th + 4)
        cv2.rectangle(canvas, (x, label_y - th - 4), (x + tw + 4, label_y + 2), colour, -1)
        text_colour = (0, 0, 0) if cls_id in (2, 4) else (255, 255, 255)
        cv2.putText(canvas, label, (x + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, text_colour, 1, cv2.LINE_AA)
    return canvas


def save_qc_figure(image: np.ndarray, true_mask: np.ndarray | None,
                   pred_mask: np.ndarray, path, title: str = "") -> Path:
    """Side-by-side original / GT / prediction figure for visual QC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [(to_rgb(image), "Image")]
    if true_mask is not None:
        panels.append((colorize_mask(true_mask), "Ground truth"))
    panels.append((colorize_mask(pred_mask), "Prediction"))
    panels.append((overlay_mask(image, pred_mask), "Overlay"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (panel, panel_title) in zip(axes, panels):
        ax.imshow(panel)
        ax.set_title(panel_title)
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

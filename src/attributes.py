"""Structured defect attributes + template descriptions (SteelDefectX T3/T4).

Following Zhao et al., "SteelDefectX" (arXiv:2603.21824): most sample-level
attributes can be derived deterministically from the mask and image
statistics - no LLM needed. Per detected component we compute:

    shape               linear / elongated / circular / patch-like / irregular / diffuse
                        (PCA elongation + circularity + extent rules)
    direction           horizontal / vertical / diagonal / none (PCA principal axis)
    position            3x3 grid cell of the centroid (e.g. "top-left", "center")
    scale               tiny/small/medium/large/extensive by area ratio
                        (paper thresholds: r<.01, .01-.03, .03-.10, .10-.25, >.25;
                        note most defects on 256x1600 strips land in tiny/small)
    polarity            bright/dark/neutral from mean intensity inside the
                        component vs a surrounding ring (paper: |diff|>5)
    saliency            low/medium/high from |diff| (paper: <10, 10-40, >40)
    spatial_distribution isolated / clustered / scattered (component centroids)
    number_of_defects   components of this class in the image

``describe_detection`` renders these into the paper's T4-style template
sentence for operator reports (predict.py JSON, Streamlit app).
"""

from __future__ import annotations

import cv2
import numpy as np

from src.constants import CLASS_LABELS

SCALE_BANDS = [(0.01, "tiny"), (0.03, "small"), (0.10, "medium"),
               (0.25, "large"), (np.inf, "extensive")]

_GRID_ROWS = ["top", "middle", "bottom"]
_GRID_COLS = ["left", "center", "right"]


def scale_band(area_ratio: float) -> str:
    for upper, label in SCALE_BANDS:
        if area_ratio < upper:
            return label
    return "extensive"


def _pca(coords_yx: np.ndarray) -> tuple[np.ndarray, float]:
    """Principal axis (unit vector in x,y) and elongation sqrt(l1/l2)."""
    pts = coords_yx.astype(np.float64)
    pts = pts - pts.mean(axis=0)
    if len(pts) < 3:
        return np.array([1.0, 0.0]), 1.0
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending
    axis = eigvecs[:, -1]  # (y, x) order to match coords input below
    l1, l2 = max(float(eigvals[-1]), 1e-9), max(float(eigvals[0]), 1e-9)
    return axis, float(np.sqrt(l1 / l2))


def classify_shape(elongation: float, circularity: float, extent: float) -> str:
    if elongation >= 5.0:
        return "linear"
    if elongation >= 2.5:
        return "elongated"
    if circularity >= 0.65:
        return "circular"
    if extent >= 0.65:
        return "patch-like"
    if circularity >= 0.35:
        return "irregular"
    return "diffuse"


def classify_direction(axis_yx: np.ndarray, elongation: float) -> str:
    if elongation < 1.5:
        return "none"
    angle = float(np.degrees(np.arctan2(axis_yx[0], axis_yx[1]))) % 180.0
    if angle < 22.5 or angle > 157.5:
        return "horizontal"
    if 67.5 <= angle <= 112.5:
        return "vertical"
    return "diagonal"


def grid_position(centroid_x: float, centroid_y: float, width: int, height: int) -> str:
    col = min(int(centroid_x / max(width, 1) * 3), 2)
    row = min(int(centroid_y / max(height, 1) * 3), 2)
    if _GRID_ROWS[row] == "middle" and _GRID_COLS[col] == "center":
        return "center"
    if _GRID_ROWS[row] == "middle":
        return _GRID_COLS[col]
    if _GRID_COLS[col] == "center":
        return _GRID_ROWS[row]
    return f"{_GRID_ROWS[row]}-{_GRID_COLS[col]}"


def spatial_distribution(centroids_xy: list[tuple[float, float]],
                         width: int, height: int) -> str:
    if len(centroids_xy) <= 1:
        return "isolated"
    diag = float(np.hypot(width, height))
    pts = np.array(centroids_xy, dtype=np.float64)
    # Mean nearest-neighbour distance, normalised by the image diagonal.
    dists = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dists, np.inf)
    mean_nn = float(dists.min(axis=1).mean()) / max(diag, 1.0)
    return "clustered" if mean_nn < 0.20 else "scattered"


def polarity_saliency(component: np.ndarray, image_gray: np.ndarray,
                      all_defect_mask: np.ndarray) -> tuple[str, str, float]:
    """Brightness of the defect vs its immediate surroundings (paper's rule)."""
    comp_u8 = component.astype(np.uint8)
    dilated = cv2.dilate(comp_u8, np.ones((21, 21), np.uint8))
    ring = (dilated > 0) & ~component & (all_defect_mask == 0)
    if ring.sum() < 10:  # component touches everything - fall back to global bg
        ring = all_defect_mask == 0
    if ring.sum() == 0 or component.sum() == 0:
        return "neutral", "low", 0.0
    diff = float(image_gray[component].mean() - image_gray[ring].mean())
    polarity = "bright" if diff > 5 else "dark" if diff < -5 else "neutral"
    saliency = "high" if abs(diff) > 40 else "medium" if abs(diff) >= 10 else "low"
    return polarity, saliency, diff


def component_attributes(component: np.ndarray, image_gray: np.ndarray,
                         all_defect_mask: np.ndarray, class_id: int,
                         centroids_xy: list[tuple[float, float]]) -> dict:
    """All T3-style attributes for one connected component."""
    height, width = component.shape
    ys, xs = np.nonzero(component)
    area = int(len(xs))
    area_ratio = area / max(height * width, 1)
    axis, elongation = _pca(np.stack([ys, xs], axis=1))
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    extent = area / max((x1 - x0 + 1) * (y1 - y0 + 1), 1)
    contours, _ = cv2.findContours(component.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
    circularity = 4 * np.pi * area / max(perimeter ** 2, 1.0)
    polarity, saliency, diff = polarity_saliency(component, image_gray, all_defect_mask)
    return {
        "shape": classify_shape(elongation, float(circularity), float(extent)),
        "direction": classify_direction(axis, elongation),
        "position": grid_position(float(xs.mean()), float(ys.mean()), width, height),
        "scale": scale_band(area_ratio),
        "polarity": polarity,
        "saliency": saliency,
        "intensity_diff": round(diff, 2),
        "spatial_distribution": spatial_distribution(centroids_xy, width, height),
        "number_of_defects": len(centroids_xy),
        "area_ratio": round(float(area_ratio), 6),
        "elongation": round(float(elongation), 2),
    }


def describe_detection(class_id: int, attrs: dict) -> str:
    """T4-style template sentence from structured attributes."""
    label = CLASS_LABELS.get(class_id, f"class {class_id}").lower()
    direction_clause = (f" It extends in a {attrs['direction']} direction."
                        if attrs.get("direction") not in (None, "none") else "")
    return (
        f"A {attrs.get('scale', '')} {attrs.get('polarity', '')} {label} is observed "
        f"on the steel surface. It has a {attrs.get('shape', 'irregular')} shape."
        f"{direction_clause} The defects are {attrs.get('spatial_distribution', 'isolated')}, "
        f"consisting of {attrs.get('number_of_defects', 1)} region(s) of this type, mainly "
        f"located at {attrs.get('position', 'center')}. The defect exhibits "
        f"{attrs.get('saliency', 'medium')} saliency."
    )

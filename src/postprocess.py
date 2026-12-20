"""Turn a predicted probability map into inspection-ready defect evidence.

One detection per connected component per defect class, with everything an
operator / PLC log needs: class (WHAT), bounding box + centroid (WHERE),
pixel area / shape (HOW MUCH) and mean component confidence (HOW CONFIDENT).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from src.constants import CLASS_NAMES, DEFECT_CLASS_IDS


@dataclass
class DefectDetection:
    class_id: int
    class_name: str
    bbox_x: int
    bbox_y: int
    bbox_width: int
    bbox_height: int
    centroid_x: float
    centroid_y: float
    area_pixels: int
    area_fraction: float
    mean_confidence: float
    max_confidence: float
    perimeter_pixels: float
    extent: float          # area / bbox area (shape fill)
    aspect_ratio: float    # width / height of bbox
    severity: str = "minor"  # minor / moderate / severe, from area fraction
    # SteelDefectX-style structured attributes (src/attributes.py); populated
    # when the source image is passed to extract_detections.
    attributes: dict = field(default_factory=dict)
    description: str = ""  # T4 template sentence rendered from attributes

    def to_dict(self) -> dict:
        return asdict(self)


def severity_for(area_fraction: float) -> str:
    """Operator-facing severity grade from defect area share of the strip.

    Thresholds are deliberately simple fractions of the whole image
    (0.2% / 2% - on a 256x1600 strip that is ~800px / ~8,000px). Tune them
    to your plant's grading rules; they only grade, never detect.
    """
    if area_fraction >= 0.02:
        return "severe"
    if area_fraction >= 0.002:
        return "moderate"
    return "minor"


def apply_thresholds(prob_map: np.ndarray, thresholds: float | dict[int, float] = 0.5) -> np.ndarray:
    """Argmax mask, suppressing pixels whose winning class is below threshold.

    ``thresholds`` is either one float (all classes) or a per-class dict
    (used for class calibration experiments, e.g. lowering the threshold for
    a rare class on the validation split only).
    """
    pred = prob_map.argmax(axis=2).astype(np.uint8)
    max_prob = prob_map.max(axis=2)
    if isinstance(thresholds, dict):
        thr_map = np.full(prob_map.shape[:2], 0.5, dtype=np.float32)
        for cls_id, thr in thresholds.items():
            thr_map[pred == cls_id] = float(thr)
    else:
        thr_map = float(thresholds)
    pred[max_prob < thr_map] = 0
    return pred


def clean_mask(mask: np.ndarray, min_area: int = 32,
               morphology: bool = False) -> np.ndarray:
    """Drop connected components smaller than ``min_area`` (speckle noise).

    With ``morphology=True`` each class mask is closed (3x3) first, which
    bridges 1px gaps in thin scratches and fills pinholes in scale patches.
    It can also merge components that are 1-2px apart, so it is off by
    default - A/B it on validation.
    """
    cleaned = np.zeros_like(mask)
    kernel = np.ones((3, 3), np.uint8)
    for cls_id in DEFECT_CLASS_IDS:
        binary = (mask == cls_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        if morphology:
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label in range(1, num_labels):
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == label] = cls_id
    return cleaned


def extract_detections(prob_map: np.ndarray, mask: np.ndarray,
                       min_area: int = 32,
                       image: np.ndarray | None = None) -> list[DefectDetection]:
    """Connected-component detections. Pass the (grayscale) source ``image``
    to also populate structured attributes + a template description per
    detection (src/attributes.py)."""
    height, width = mask.shape
    detections: list[DefectDetection] = []
    for cls_id in DEFECT_CLASS_IDS:
        binary = (mask == cls_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8)
        cls_prob = prob_map[:, :, cls_id]
        kept_labels = [lab for lab in range(1, num_labels)
                       if stats[lab, cv2.CC_STAT_AREA] >= min_area]
        kept_centroids = [(float(centroids[lab][0]), float(centroids[lab][1]))
                          for lab in kept_labels]
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            component = labels == label
            component_prob = cls_prob[component]
            contours, _ = cv2.findContours(
                component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perimeter = float(cv2.arcLength(contours[0], True)) if contours else 0.0
            attrs, description = {}, ""
            if image is not None:
                from src.attributes import component_attributes, describe_detection
                attrs = component_attributes(component, image, mask, cls_id, kept_centroids)
                description = describe_detection(cls_id, attrs)
            detections.append(DefectDetection(
                class_id=cls_id,
                class_name=CLASS_NAMES[cls_id],
                bbox_x=x, bbox_y=y, bbox_width=w, bbox_height=h,
                centroid_x=float(centroids[label][0]),
                centroid_y=float(centroids[label][1]),
                area_pixels=area,
                area_fraction=float(area / (height * width)),
                mean_confidence=float(component_prob.mean()),
                max_confidence=float(component_prob.max()),
                perimeter_pixels=perimeter,
                extent=float(area / max(w * h, 1)),
                aspect_ratio=float(w / max(h, 1)),
                severity=severity_for(area / (height * width)),
                attributes=attrs,
                description=description,
            ))
    # Largest / most confident first - operators review these first.
    detections.sort(key=lambda d: (d.area_pixels, d.mean_confidence), reverse=True)
    return detections


def summarize_detections(detections: list[DefectDetection]) -> dict:
    per_class = {}
    for cls_id in DEFECT_CLASS_IDS:
        items = [d for d in detections if d.class_id == cls_id]
        per_class[CLASS_NAMES[cls_id]] = {
            "count": len(items),
            "total_area_pixels": int(sum(d.area_pixels for d in items)),
            "mean_confidence": float(np.mean([d.mean_confidence for d in items]))
                               if items else 0.0,
        }
    return {
        "total_defects": len(detections),
        "severity_counts": {sev: sum(1 for d in detections if d.severity == sev)
                            for sev in ("minor", "moderate", "severe")},
        "classes_found": sorted({d.class_name for d in detections}),
        "per_class": per_class,
        "total_defect_area_pixels": int(sum(d.area_pixels for d in detections)),
    }

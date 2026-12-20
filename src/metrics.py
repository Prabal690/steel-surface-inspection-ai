"""Per-class Dice / IoU reporting (the deck's headline metric is
*Mean Defect Dice* = mean Dice over classes 1..4, background excluded, so a
rare class collapsing to 0.0000 - as in Exp 5 - cannot hide)."""

from __future__ import annotations

import numpy as np

from src.constants import CLASS_NAMES, DEFECT_CLASS_IDS, NUM_CLASSES


class MetricsAccumulator:
    def __init__(self, num_classes: int = NUM_CLASSES):
        self.num_classes = num_classes
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred = np.asarray(pred).ravel().astype(np.int64)
        target = np.asarray(target).ravel().astype(np.int64)
        idx = target * self.num_classes + pred
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def update_from_logits(self, logits, target) -> None:
        pred = logits.argmax(dim=1)
        self.update(pred.detach().cpu().numpy(), target.detach().cpu().numpy())

    def compute(self) -> dict:
        cm = self.confusion.astype(np.float64)
        per_class = {}
        for c in range(self.num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            # denom==0 means the class appears in neither GT nor prediction:
            # per-class dice is defined as 1.0 there, but the class is excluded
            # from the mean below (a class truly absent from the whole split
            # must not inflate the score). A class present in GT but never
            # predicted still scores 0.0 - the Exp 5 failure mode stays visible.
            dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
            per_class[CLASS_NAMES[c]] = {
                "dice": float(dice), "iou": float(iou),
                "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
                "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
                "support_pixels": int(cm[c, :].sum()),
            }
        present = [c for c in DEFECT_CLASS_IDS
                   if per_class[CLASS_NAMES[c]]["support_pixels"] > 0
                   or cm[:, c].sum() > 0]
        defect_dice = [per_class[CLASS_NAMES[c]]["dice"] for c in present]
        defect_iou = [per_class[CLASS_NAMES[c]]["iou"] for c in present]
        total = cm.sum()
        return {
            "per_class": per_class,
            "mean_defect_dice": float(np.mean(defect_dice)) if defect_dice else 0.0,
            "mean_defect_iou": float(np.mean(defect_iou)) if defect_iou else 0.0,
            "mean_dice_all_classes": float(np.mean(
                [per_class[CLASS_NAMES[c]]["dice"] for c in range(self.num_classes)])),
            "pixel_accuracy": float(np.trace(cm) / total) if total > 0 else 0.0,
        }

    def reset(self) -> None:
        self.confusion[:] = 0


def evaluate_arrays(pred: np.ndarray, target: np.ndarray,
                    num_classes: int = NUM_CLASSES) -> dict:
    acc = MetricsAccumulator(num_classes)
    acc.update(pred, target)
    return acc.compute()


def _boundary(binary: np.ndarray) -> np.ndarray:
    import cv2
    eroded = cv2.erode(binary, np.ones((3, 3), np.uint8))
    return (binary > 0) & (eroded == 0)


def boundary_f1(pred: np.ndarray, target: np.ndarray, tolerance: int = 2) -> dict:
    """Boundary F1 within ``tolerance`` px, per defect class (deck: boundary
    quality is a planned experiment axis, so measure it separately from Dice).

    A predicted boundary pixel counts as correct if it lies within
    ``tolerance`` px of a ground-truth boundary pixel (and vice versa for
    recall). Classes absent from both masks are skipped; a class present in
    only one of them scores 0.
    """
    import cv2

    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    per_class = {}
    for cls_id in DEFECT_CLASS_IDS:
        pred_bin = (pred == cls_id).astype(np.uint8)
        true_bin = (target == cls_id).astype(np.uint8)
        if pred_bin.sum() == 0 and true_bin.sum() == 0:
            continue
        if pred_bin.sum() == 0 or true_bin.sum() == 0:
            per_class[CLASS_NAMES[cls_id]] = 0.0
            continue
        pred_b = _boundary(pred_bin)
        true_b = _boundary(true_bin)
        precision = float((pred_b & (cv2.dilate(true_b.astype(np.uint8), kernel) > 0)).sum()
                          / max(pred_b.sum(), 1))
        recall = float((true_b & (cv2.dilate(pred_b.astype(np.uint8), kernel) > 0)).sum()
                       / max(true_b.sum(), 1))
        per_class[CLASS_NAMES[cls_id]] = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0)
    return {
        "per_class": per_class,
        "mean_boundary_f1": float(np.mean(list(per_class.values()))) if per_class else 1.0,
    }

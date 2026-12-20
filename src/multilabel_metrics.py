"""Explicit multi-label segmentation, image-classification, and alarm metrics."""

from __future__ import annotations

import numpy as np
import torch

from src.models.multilabel import NUM_DEFECT_CHANNELS

CLASS_KEYS = [f"class_{class_id}" for class_id in range(1, NUM_DEFECT_CHANNELS + 1)]


class MultiLabelMetricsAccumulator:
    def __init__(self, threshold: float = 0.5, device: str | torch.device = "cpu",
                 image_metrics: bool = False):
        self.threshold = threshold
        self.device = torch.device(device)
        self.image_metrics = image_metrics
        self.tp = torch.zeros(NUM_DEFECT_CHANNELS, dtype=torch.int64, device=self.device)
        self.fp = torch.zeros_like(self.tp)
        self.fn = torch.zeros_like(self.tp)
        self.competition_dice_sum = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.float64)
        self.competition_dice_count = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)
        self.positive_dice_sum = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.float64)
        self.positive_dice_count = np.zeros(NUM_DEFECT_CHANNELS, dtype=np.int64)
        self.image_targets: dict[str, np.ndarray] = {}
        self.image_predictions: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor,
               image_ids: list[str] | None = None) -> None:
        self.update_probabilities(torch.sigmoid(logits.float()), target, image_ids)

    @torch.no_grad()
    def update_probabilities(self, probabilities: torch.Tensor, target: torch.Tensor,
                             image_ids: list[str] | None = None) -> None:
        if probabilities.shape != target.shape or probabilities.ndim != 4:
            raise ValueError(
                f"Expected matching [batch, 4, height, width] tensors; "
                f"got probabilities={tuple(probabilities.shape)}, target={tuple(target.shape)}")
        predicted = probabilities >= self.threshold
        truth = target >= 0.5
        dims = (0, 2, 3)
        self.tp += (predicted & truth).sum(dims).to(self.device)
        self.fp += (predicted & ~truth).sum(dims).to(self.device)
        self.fn += (~predicted & truth).sum(dims).to(self.device)

        if not self.image_metrics:
            return
        if image_ids is None or len(image_ids) != probabilities.shape[0]:
            raise ValueError("image_ids matching the batch are required for image-level metrics")

        pred_np = predicted.cpu().numpy()
        truth_np = truth.cpu().numpy()
        for index, image_id in enumerate(image_ids):
            true_pixels = truth_np[index].sum(axis=(1, 2))
            predicted_pixels = pred_np[index].sum(axis=(1, 2))
            intersections = (truth_np[index] & pred_np[index]).sum(axis=(1, 2))
            denominators = true_pixels + predicted_pixels
            dice = np.divide(
                2 * intersections, denominators,
                out=np.ones(NUM_DEFECT_CHANNELS, dtype=np.float64),
                where=denominators > 0,
            )
            self.competition_dice_sum += dice
            self.competition_dice_count += 1
            positive = true_pixels > 0
            self.positive_dice_sum += dice * positive
            self.positive_dice_count += positive.astype(np.int64)

            key = str(image_id)
            self.image_targets.setdefault(key, np.zeros(NUM_DEFECT_CHANNELS, dtype=bool))
            self.image_predictions.setdefault(key, np.zeros(NUM_DEFECT_CHANNELS, dtype=bool))
            self.image_targets[key] |= true_pixels > 0
            self.image_predictions[key] |= predicted_pixels > 0

    def compute(self) -> dict:
        tp = self.tp.cpu().numpy().astype(np.float64)
        fp = self.fp.cpu().numpy().astype(np.float64)
        fn = self.fn.cpu().numpy().astype(np.float64)
        denominators = 2 * tp + fp + fn
        pooled_dice = np.divide(2 * tp, denominators,
                                out=np.ones_like(tp), where=denominators > 0)
        present_classes = (tp + fn + fp) > 0
        mean_defect_dice = (float(pooled_dice[present_classes].mean())
                            if present_classes.any() else 0.0)
        total_denominator = 2 * tp.sum() + fp.sum() + fn.sum()
        pooled_pixel_dice = (
            float(2 * tp.sum() / total_denominator) if total_denominator else 1.0)
        union = tp + fp + fn
        iou = np.divide(tp, union, out=np.ones_like(tp), where=union > 0)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=tp + fn > 0)
        per_class = {
            CLASS_KEYS[i]: {
                "pooled_dice": float(pooled_dice[i]),
                "iou": float(iou[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "support_pixels": int(tp[i] + fn[i]),
            }
            for i in range(NUM_DEFECT_CHANNELS)
        }
        result = {
            "mean_defect_dice": mean_defect_dice,
            "pooled_pixel_dice": pooled_pixel_dice,
            "per_class": per_class,
        }
        if self.image_metrics:
            positive_dice = np.divide(
                self.positive_dice_sum, self.positive_dice_count,
                out=np.full(NUM_DEFECT_CHANNELS, np.nan, dtype=np.float64),
                where=self.positive_dice_count > 0,
            )
            competition_dice = np.divide(
                self.competition_dice_sum, self.competition_dice_count,
                out=np.full(NUM_DEFECT_CHANNELS, np.nan, dtype=np.float64),
                where=self.competition_dice_count > 0,
            )
            target_labels = np.stack(list(self.image_targets.values())) \
                if self.image_targets else np.zeros((0, NUM_DEFECT_CHANNELS), dtype=bool)
            predicted_labels = np.stack(list(self.image_predictions.values())) \
                if self.image_predictions else np.zeros((0, NUM_DEFECT_CHANNELS), dtype=bool)
            image_tp = (target_labels & predicted_labels).sum(axis=0)
            image_fp = (~target_labels & predicted_labels).sum(axis=0)
            image_fn = (target_labels & ~predicted_labels).sum(axis=0)
            image_precision = np.divide(
                image_tp, image_tp + image_fp, out=np.zeros(NUM_DEFECT_CHANNELS),
                where=image_tp + image_fp > 0)
            image_recall = np.divide(
                image_tp, image_tp + image_fn, out=np.zeros(NUM_DEFECT_CHANNELS),
                where=image_tp + image_fn > 0)
            f1_denominator = 2 * image_tp + image_fp + image_fn
            image_f1 = np.divide(
                2 * image_tp, f1_denominator,
                out=np.zeros(NUM_DEFECT_CHANNELS, dtype=np.float64),
                where=f1_denominator > 0,
            )
            normal = ~target_labels.any(axis=1)
            false_alarm_images = int((predicted_labels.any(axis=1) & normal).sum())
            normal_images = int(normal.sum())
            positive_pairs = int(target_labels.sum())
            missed_pairs = int((target_labels & ~predicted_labels).sum())
            result.update({
                "competition_style_dice": float(np.nanmean(competition_dice))
                if np.isfinite(competition_dice).any() else 0.0,
                "positive_mask_dice": float(np.nanmean(positive_dice))
                if np.isfinite(positive_dice).any() else 0.0,
                "image_classification_macro_f1": float(image_f1.mean()),
                "false_alarm_rate_on_normal_images": (
                    false_alarm_images / normal_images if normal_images else 0.0),
                "missed_defect_rate": missed_pairs / positive_pairs if positive_pairs else 0.0,
                "image_count": int(len(self.image_targets)),
                "normal_image_count": normal_images,
                "positive_image_class_pairs": positive_pairs,
                "false_alarm_images": false_alarm_images,
                "missed_image_class_pairs": missed_pairs,
                "per_class_competition_dice": {
                    CLASS_KEYS[i]: (float(competition_dice[i])
                                    if np.isfinite(competition_dice[i]) else None)
                    for i in range(NUM_DEFECT_CHANNELS)
                },
                "per_class_positive_mask_dice": {
                    CLASS_KEYS[i]: (float(positive_dice[i])
                                    if np.isfinite(positive_dice[i]) else None)
                    for i in range(NUM_DEFECT_CHANNELS)
                },
                "per_class_image_precision": {
                    CLASS_KEYS[i]: float(image_precision[i])
                    for i in range(NUM_DEFECT_CHANNELS)
                },
                "per_class_image_recall": {
                    CLASS_KEYS[i]: float(image_recall[i])
                    for i in range(NUM_DEFECT_CHANNELS)
                },
                "per_class_image_f1": {
                    CLASS_KEYS[i]: float(image_f1[i]) for i in range(NUM_DEFECT_CHANNELS)
                },
            })
        return result

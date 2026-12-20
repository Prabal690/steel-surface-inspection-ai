"""Conformal Risk Control (CRC) for segmentation thresholds.

Adapted from Shen & Liu, "Conformal Segmentation in Industrial Surface
Defect Detection with Statistical Guarantees" (arXiv:2504.17721), which
applies CRC (Angelopoulos et al.) to steel defect segmentation: instead of
picking the threshold that maximises Dice, pick the most sensitive
threshold whose *expected* per-image risk on unseen data is statistically
controlled at a user-chosen level alpha.

Two risks are supported, per defect class c (one-vs-rest on the softmax
probability map):

    FDR_i(t) = FP_i(t) / max(|S_i(t)|, 1)          (1 - precision; false alarms)
    FNR_i(t) = FN_i(t) / (#GT pixels of class c)   (missed defect share)

where S_i(t) = {pixels with p_c >= t} on calibration image i. FDR is
averaged over ALL calibration images (an empty set scores 0); FNR over
images that actually contain class c (undefined otherwise).

Threshold selection uses the finite-sample CRC correction: choose the
smallest threshold t (largest prediction set) such that

    (n * Lbar(t) + B) / (n + 1) <= alpha,   B = 1 (loss bound),

and every larger threshold also satisfies it (suffix-feasible scan, so a
non-monotone empirical risk wiggle cannot sneak a bad threshold in).
Under exchangeability of calibration and test data this bounds
E[risk on a future image] <= alpha.

Caveats, honestly: the guarantee is marginal (averaged over the test
distribution), not per-image and not conditional on class/image content;
it assumes calibration and deployment data are exchangeable - steel grade,
lighting or camera drift breaks it, so recalibrate after domain changes.
Multi-class sets can overlap when thresholds are < 0.5; resolve by argmax
probability among the classes whose set contains the pixel (see
src/postprocess.apply_thresholds, which already does exactly this).
"""

from __future__ import annotations

import numpy as np


def per_image_losses(prob_c: np.ndarray, gt_c: np.ndarray,
                     thresholds: np.ndarray, grid_min: float) -> dict:
    """FDR/FNR loss of one image/class at every grid threshold.

    Uses candidate pixels only (GT positives union prob >= grid_min) with a
    cumulative-TP sweep, so this is exact for thresholds >= grid_min without
    re-scanning the full image per threshold.

    Returns dict with arrays broadcast over ``thresholds``:
    fdr, fnr (nan if the class is absent from GT), set_size (pixels).
    """
    total_pos = int(gt_c.sum())
    cand = gt_c | (prob_c >= grid_min)
    if cand.any():
        probs = prob_c[cand]
        gt = gt_c[cand].astype(np.int64)
        order = np.argsort(-probs)
        cum_tp_desc = np.cumsum(gt[order])
        ascending = probs[order][::-1]
        k = ascending.size - np.searchsorted(ascending, thresholds, side="left")
        tp = np.where(k > 0, cum_tp_desc[np.clip(k - 1, 0, cum_tp_desc.size - 1)], 0.0)
    else:
        k = np.zeros_like(thresholds, dtype=np.int64)
        tp = np.zeros_like(thresholds, dtype=np.float64)
    fp = k - tp
    fn = total_pos - tp
    fdr = np.where(k > 0, fp / np.maximum(k, 1), 0.0)
    fnr = fn / total_pos if total_pos > 0 else np.full_like(fdr, np.nan, dtype=np.float64)
    return {"fdr": fdr.astype(np.float64), "fnr": np.asarray(fnr, dtype=np.float64),
            "set_size": k.astype(np.float64), "total_pos": total_pos}


def corrected_risk(empirical_risk: np.ndarray, n: int, bound: float = 1.0) -> np.ndarray:
    """Finite-sample CRC correction: (n*Lbar + B) / (n+1)."""
    if n == 0:
        return np.full_like(np.asarray(empirical_risk, dtype=np.float64), np.nan)
    return (n * np.asarray(empirical_risk, dtype=np.float64) + bound) / (n + 1)


def select_threshold_crc(empirical_risk: np.ndarray, thresholds: np.ndarray,
                         alpha: float, n: int) -> dict:
    """Smallest threshold whose corrected risk (and all larger thresholds')
    stays <= alpha. Falls back to the most conservative threshold with a
    warning flag if even that cannot meet alpha."""
    thresholds = np.asarray(thresholds, dtype=np.float64)
    corr = corrected_risk(empirical_risk, n)
    chosen_idx = len(thresholds) - 1
    guaranteed = bool(corr[chosen_idx] <= alpha) if n > 0 else False
    # Suffix scan from the most conservative (largest) threshold downwards.
    idx = len(thresholds) - 1
    while idx >= 0 and n > 0 and corr[idx] <= alpha:
        chosen_idx = idx
        idx -= 1
    return {
        "threshold": float(thresholds[chosen_idx]),
        "empirical_risk_at_threshold": float(empirical_risk[chosen_idx]) if n > 0 else None,
        "corrected_risk_at_threshold": float(corr[chosen_idx]) if n > 0 else None,
        "guarantee_met_on_calibration": guaranteed,
        "n_calibration": int(n),
    }

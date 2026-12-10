"""Score calibration utilities for the anomaly ensemble."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import rankdata


def _normalize_score_matrix(scores_matrix: np.ndarray) -> np.ndarray:
    """Empirical rank-based quantile normalize anomaly-oriented scores to [0, 1]."""
    scores = np.asarray(scores_matrix, dtype=float).copy()
    if scores.ndim != 2:
        raise ValueError("scores_matrix must be a 2-D array.")
    n_samples, n_cols = scores.shape
    if n_samples == 0 or n_cols == 0:
        return np.zeros(scores.shape, dtype=float)

    normalized = np.zeros(scores.shape, dtype=float)
    for column_index in range(n_cols):
        column = scores[:, column_index]
        finite_mask = np.isfinite(column)
        if not finite_mask.any():
            continue
        finite_min = float(column[finite_mask].min())
        col_clean = np.where(finite_mask, column, finite_min)
        if np.ptp(col_clean) <= 1e-12 or n_samples == 1:
            normalized[:, column_index] = 0.0
            continue
        ranks = rankdata(col_clean, method="average")
        normalized[:, column_index] = np.clip((ranks - 1.0) / (n_samples - 1.0), 0.0, 1.0)

    return normalized


def _compute_z_matrix(scores: np.ndarray) -> np.ndarray:
    """Compute column-wise robust z-scores (MAD-consistent scale, std fallback)."""
    n_samples, n_models = scores.shape
    z_cols = np.zeros((n_samples, n_models), dtype=float)
    for col_idx in range(n_models):
        col = scores[:, col_idx]
        finite = np.isfinite(col)
        if not finite.any():
            continue
        col_clean = np.where(finite, col, float(col[finite].min()))
        med = float(np.median(col_clean))
        mad = float(np.median(np.abs(col_clean - med)))
        scale = 1.4826 * mad if mad > 1e-9 else float(np.std(col_clean))
        if scale > 1e-9:
            z_cols[:, col_idx] = (col_clean - med) / scale
    return z_cols


def compute_individual_flags(
    scores_matrix: np.ndarray,
    normalized_scores: np.ndarray,
    threshold_mode: str = "adaptive_3sigma",
    contamination: float = 0.05,
    k_sigma: float = 3.0,
) -> np.ndarray:
    """Derive per-detector binary anomaly votes aligned with the active threshold mode."""
    scores = np.asarray(scores_matrix, dtype=float)
    if threshold_mode == "adaptive_3sigma":
        z_cols = _compute_z_matrix(scores)
        per_model_z = max(1.5, 0.75 * float(k_sigma)) if float(k_sigma) > 0.0 else 0.0
        return (z_cols >= per_model_z).astype(int)
    return (normalized_scores >= (1.0 - float(contamination))).astype(int)


def calibrate_ensemble_scores(
    scores_matrix: np.ndarray,
    threshold_mode: str = "adaptive_3sigma",
    contamination: float = 0.05,
    k_sigma: float = 3.0,
    min_vote_ratio: float = 0.66,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Calibrate multi-model scores using rank-quantile mapping and adaptive 3-sigma / quantile cutoffs."""
    scores = np.asarray(scores_matrix, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores_matrix must be a 2-D array.")
    if threshold_mode not in {"adaptive_3sigma", "fixed_quantile"}:
        raise ValueError("threshold_mode must be 'adaptive_3sigma' or 'fixed_quantile'.")
    if not 0.0 < contamination < 1.0:
        raise ValueError("contamination must be between 0 and 1.")
    if k_sigma < 0.0:
        raise ValueError("k_sigma must be non-negative.")
    if not 0.0 < min_vote_ratio <= 1.0:
        raise ValueError("min_vote_ratio must be in (0, 1].")

    n_samples, n_models = scores.shape
    if n_samples == 0 or n_models == 0:
        return (
            np.zeros(n_samples, dtype=int),
            np.zeros(n_samples, dtype=float),
            0.0,
        )

    normalized_scores = _normalize_score_matrix(scores)
    ensemble_score = np.mean(normalized_scores, axis=1)
    individual_flags = compute_individual_flags(
        scores,
        normalized_scores,
        threshold_mode=threshold_mode,
        contamination=contamination,
        k_sigma=k_sigma,
    )
    vote_counts = np.sum(individual_flags, axis=1)
    required_votes = int(np.ceil(min_vote_ratio * n_models))

    if threshold_mode == "adaptive_3sigma":
        # Compute standardized detector deviations for k-sigma extreme tail gating
        # while keeping ensemble_score rank-calibrated in [0, 1].
        z_cols = _compute_z_matrix(scores)
        z_ensemble = np.mean(z_cols, axis=1)
        tail_mask = (z_ensemble >= float(k_sigma)) & (vote_counts >= required_votes)
        if np.any(tail_mask):
            dynamic_cutoff = float(np.min(ensemble_score[tail_mask]))
        else:
            dynamic_cutoff = float(np.max(ensemble_score)) + 1.0
    else:
        dynamic_cutoff = float(np.quantile(ensemble_score, 1.0 - contamination))

    anomaly_flags = (
        (ensemble_score >= dynamic_cutoff)
        & (vote_counts >= required_votes)
    ).astype(int)

    return anomaly_flags, ensemble_score, float(dynamic_cutoff)

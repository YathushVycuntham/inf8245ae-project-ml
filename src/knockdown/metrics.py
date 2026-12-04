"""Exact competition evaluation metric: entry-wise Pearson correlation over scored genes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def pearson_entry(
    y_true_row: np.ndarray,
    y_pred_row: np.ndarray,
    skip_idx: int | None = None,
) -> float:
    """Compute Pearson correlation for one perturbation entry over scored genes.

    Skips ``skip_idx`` (the knocked-down gene if present in the 500 scored genes)
    and any NaN entries in ``y_true_row``. Returns ``0.0`` when either vector is
    constant, matching the competition scoring rule.
    """
    mask = ~np.isnan(y_true_row)
    if skip_idx is not None and 0 <= skip_idx < y_true_row.shape[0]:
        mask[skip_idx] = False

    yt = y_true_row[mask].astype(np.float64, copy=False)
    yp = y_pred_row[mask].astype(np.float64, copy=False)

    if yt.size < 2:
        return 0.0
    if not np.all(np.isfinite(yp)):
        raise ValueError("Predictions contain NaN or infinite values.")

    yt_c = yt - yt.mean()
    yp_c = yp - yp.mean()
    denom = np.sqrt(np.dot(yt_c, yt_c) * np.dot(yp_c, yp_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(yt_c, yp_c) / denom)


def score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: Sequence[str] | None = None,
    scored_genes: Sequence[str] | None = None,
    return_per_entry: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Compute the mean entry-wise Pearson correlation over all entries.

    Parameters
    ----------
    y_true:
        Ground-truth array of shape ``(n_entries, n_scored_genes)``.
    y_pred:
        Predicted array of shape ``(n_entries, n_scored_genes)``.
    target_genes:
        Knocked-down Ensembl gene ID per row. When supplied alongside
        ``scored_genes``, the knocked-down gene is skipped for that row.
    scored_genes:
        Ordered sequence of the ``n_scored_genes`` Ensembl gene IDs.
    return_per_entry:
        When True, return ``(mean_score, per_entry_scores)``.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true_arr.shape} vs y_pred {y_pred_arr.shape}")

    n_rows = y_true_arr.shape[0]
    gene_to_idx: dict[str, int] = {}
    if target_genes is not None and scored_genes is not None:
        if len(target_genes) != n_rows:
            raise ValueError(
                f"Length mismatch: target_genes ({len(target_genes)}) != n_rows ({n_rows})"
            )
        gene_to_idx = {g: i for i, g in enumerate(scored_genes)}

    scores = np.empty(n_rows, dtype=np.float64)
    for row_idx in range(n_rows):
        skip_idx = (
            gene_to_idx.get(target_genes[row_idx]) if target_genes is not None else None
        )
        scores[row_idx] = pearson_entry(y_true_arr[row_idx], y_pred_arr[row_idx], skip_idx=skip_idx)

    mean_score = float(np.mean(scores)) if n_rows > 0 else 0.0
    if return_per_entry:
        return mean_score, scores
    return mean_score

"""Cross-validation schemes and leak-free OOF evaluation for Perturb-seq."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from knockdown.data import SCORED_LINES
from knockdown.metrics import score_predictions

CV_SCHEMES: tuple[str, ...] = ("cross_line_5fold", "cross_line_10fold", "provided_val")


@dataclass(frozen=True)
class SplitResult:
    """Summary of an evaluated CV scheme."""

    scheme: str
    mean_pearson: float
    fold_std: float
    fold_pearsons: list[float]
    per_line: dict[str, float]
    per_k_scored: dict[int, float]
    n_eval_rows: int


def make_cross_line_folds(
    meta_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign deterministic cross-line folds over multi-line scored perturbations.

    Each scored-line row (``extra_line == False``) whose ``target_gene`` appears in
    ``m_g >= 2`` scored lines is assigned to a fold in ``0..n_splits-1`` such that:
    1. No ``target_gene`` ever has two scored rows in the same fold (guaranteeing at
       least ``m_g - 1 >= 1`` scored source line remains in the training fold).
    2. Row counts are balanced across ``(fold, line)`` cells.

    Single-line scored genes (``m_g == 1``) and ``extra_line`` rows receive ``-1``
    so they always remain in the training fold and are never held out.
    """
    if n_splits < 4:
        raise ValueError(f"n_splits must be >= 4 (max 4 scored lines), got {n_splits}.")

    folds = np.full(len(meta_df), -1, dtype=np.int64)
    scored_mask = ~meta_df["extra_line"].to_numpy(dtype=bool)
    scored_meta = meta_df.loc[scored_mask]

    line_to_idx = {line: i for i, line in enumerate(SCORED_LINES)}
    counts = np.zeros((n_splits, len(SCORED_LINES)), dtype=np.int64)
    totals = np.zeros(n_splits, dtype=np.int64)

    gene_groups = scored_meta.groupby("target_gene", sort=True)
    multi_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for gene, grp in gene_groups:
        if len(grp) < 2:
            continue
        items = [(int(idx), line_to_idx[str(line)]) for idx, line in zip(grp.index, grp["line"])]
        multi_genes.append((len(items), str(gene), items))

    # Process larger m_g first, shuffling deterministically within each m_g bucket.
    rng = np.random.default_rng(seed)
    multi_genes.sort(key=lambda x: (-x[0], x[1]))
    ordered_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for m_val in sorted({g[0] for g in multi_genes}, reverse=True):
        bucket = [g for g in multi_genes if g[0] == m_val]
        perm = rng.permutation(len(bucket))
        ordered_genes.extend(bucket[i] for i in perm)

    for _, _, items in ordered_genes:
        used_folds: set[int] = set()
        # Sort items slightly randomly so line-order bias is avoided.
        item_perm = rng.permutation(len(items))
        for pos in item_perm:
            row_idx, line_idx = items[pos]
            best_fold = min(
                (f for f in range(n_splits) if f not in used_folds),
                key=lambda f: (int(counts[f, line_idx]), int(totals[f]), float(rng.random())),
            )
            folds[row_idx] = best_fold
            used_folds.add(best_fold)
            counts[best_fold, line_idx] += 1
            totals[best_fold] += 1

    return folds


def iter_splits(
    meta_df: pd.DataFrame,
    scheme: str = "cross_line_5fold",
    seed: int = 42,
    include_extra_lines: bool = True,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Yield ``(fold_id, train_idx, val_idx)`` for the requested CV scheme.

    When ``include_extra_lines`` is False, ``extra_line`` rows are excluded from
    ``train_idx`` while keeping ``val_idx`` identical for apples-to-apples comparisons.
    """
    if scheme not in CV_SCHEMES:
        raise ValueError(f"Unknown CV scheme {scheme!r}; expected one of {CV_SCHEMES}.")

    extra_mask = meta_df["extra_line"].to_numpy(dtype=bool)

    if scheme == "provided_val":
        fold_col = meta_df["fold"].to_numpy()
        tr_mask = fold_col == "train"
        if not include_extra_lines:
            tr_mask &= ~extra_mask
        va_mask = fold_col == "val"
        yield 0, np.where(tr_mask)[0], np.where(va_mask)[0]
        return

    n_splits = 5 if scheme == "cross_line_5fold" else 10
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=seed)
    for fold_id in range(n_splits):
        va_mask = folds == fold_id
        tr_mask = folds != fold_id
        if not include_extra_lines:
            tr_mask &= ~extra_mask
        yield fold_id, np.where(tr_mask)[0], np.where(va_mask)[0]


def compute_k_scored_sources(
    meta_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> np.ndarray:
    """Count scored training lines available per validation row's ``target_gene``."""
    tr_meta = meta_df.iloc[train_idx]
    tr_scored = tr_meta.loc[~tr_meta["extra_line"]]
    counts = tr_scored.groupby("target_gene")["line"].nunique().to_dict()
    return np.array(
        [int(counts.get(g, 0)) for g in meta_df.iloc[val_idx]["target_gene"]],
        dtype=np.int64,
    )


def evaluate_oof(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_eval: pd.DataFrame,
    scored_genes: list[str],
    fold_ids: np.ndarray,
    k_scored: np.ndarray,
    scheme: str,
) -> SplitResult:
    """Compute exact competition OOF metrics overall, per-fold, per-line, and per-k."""
    mean_score, per_entry = score_predictions(
        y_true,
        y_pred,
        target_genes=meta_eval["target_gene"].tolist(),
        scored_genes=scored_genes,
        return_per_entry=True,
    )

    fold_pearsons = [
        float(np.mean(per_entry[fold_ids == f]))
        for f in sorted(np.unique(fold_ids).tolist())
    ]
    fold_std = float(np.std(fold_pearsons)) if len(fold_pearsons) > 1 else 0.0

    per_line: dict[str, float] = {}
    lines_arr = meta_eval["line"].to_numpy()
    for line in SCORED_LINES:
        mask = lines_arr == line
        if np.any(mask):
            per_line[line] = float(np.mean(per_entry[mask]))

    per_k_scored: dict[int, float] = {}
    for k_val in sorted(np.unique(k_scored).tolist()):
        mask = k_scored == k_val
        if np.any(mask):
            per_k_scored[int(k_val)] = float(np.mean(per_entry[mask]))

    return SplitResult(
        scheme=scheme,
        mean_pearson=float(mean_score),
        fold_std=fold_std,
        fold_pearsons=fold_pearsons,
        per_line=per_line,
        per_k_scored=per_k_scored,
        n_eval_rows=len(meta_eval),
    )

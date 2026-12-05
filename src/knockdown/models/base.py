"""Shared model protocol, source lookup structures, and leak-free feature helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from knockdown.data import EXTRA_LINES, SCORED_LINES

ALL_LINES: tuple[str, ...] = (*SCORED_LINES, *EXTRA_LINES)


@dataclass(frozen=True)
class ModelContext:
    """Static competition metadata and column mappings (no target responses)."""

    gene_cols: tuple[str, ...]
    scored_genes: tuple[str, ...]
    scored_col_idx: np.ndarray
    baseline_df: pd.DataFrame
    line_mean_df: pd.DataFrame
    genes_df: pd.DataFrame


class PerturbModel(Protocol):
    """Protocol implemented by every model in the baseline ladder."""

    name: str

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> PerturbModel:
        """Fit strictly on training-fold rows ``(meta_tr, x_tr)``."""
        ...

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        """Predict ``(len(meta_query), 500)`` scored-gene responses."""
        ...


class SourceLookup:
    """Fast index mapping ``target_gene`` -> training rows ``(row_idx, line, n_cells)``."""

    def __init__(self, meta_tr: pd.DataFrame) -> None:
        self.by_gene: dict[str, list[tuple[int, str, float]]] = {}
        self.by_line_gene: dict[tuple[str, str], int] = {}
        self.line_rows: dict[str, list[int]] = {line: [] for line in ALL_LINES}

        for row_idx, (line, gene, n_cells) in enumerate(
            zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])
        ):
            line_str = str(line)
            gene_str = str(gene)
            nc = float(n_cells)
            self.by_gene.setdefault(gene_str, []).append((row_idx, line_str, nc))
            self.by_line_gene[(line_str, gene_str)] = row_idx
            self.line_rows.setdefault(line_str, []).append(row_idx)


def impute_source_matrix(
    x: np.ndarray,
    fill_values: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Return a dense float64 copy of ``x`` with NaNs replaced by ``fill_values``."""
    out = np.array(x, dtype=np.float64, copy=True)
    nan_mask = np.isnan(out)
    if np.any(nan_mask):
        if np.ndim(fill_values) == 0:
            out[nan_mask] = float(fill_values)
        else:
            fill_arr = np.broadcast_to(np.asarray(fill_values, dtype=np.float64), out.shape)
            out[nan_mask] = fill_arr[nan_mask]
    return out


def compute_line_baseline_similarity(
    baseline_df: pd.DataFrame,
    gene_cols: tuple[str, ...],
) -> dict[tuple[str, str], float]:
    """Compute cosine similarity between cell-line centered log1p(CP10K) profiles."""
    gene_list = list(gene_cols)
    mat = np.log1p(baseline_df[gene_list].to_numpy(dtype=np.float64))
    # Fill the 4 missing extra-line genes with column mean across available lines.
    col_means = np.nanmean(mat, axis=0)
    nan_mask = np.isnan(mat)
    if np.any(nan_mask):
        mat[nan_mask] = np.broadcast_to(col_means, mat.shape)[nan_mask]
    mat_c = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(mat_c, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    mat_n = mat_c / norms

    lines = [str(x) for x in baseline_df["line"]]
    sim = mat_n @ mat_n.T
    out: dict[tuple[str, str], float] = {}
    for i, l1 in enumerate(lines):
        for j, l2 in enumerate(lines):
            out[(l1, l2)] = float(sim[i, j])
    return out

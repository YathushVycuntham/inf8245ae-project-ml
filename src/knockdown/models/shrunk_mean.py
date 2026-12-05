"""Step 0 (Anchor Mean) and Step 1 (Reliability + Line-Similarity Shrunk Mean) models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from knockdown.cv import make_cross_line_folds
from knockdown.data import SCORED_LINES
from knockdown.models.base import (
    ALL_LINES,
    ModelContext,
    SourceLookup,
    compute_line_baseline_similarity,
)


class AnchorMeanModel:
    """Step 0: Unweighted mean response of target_gene across other training lines."""

    name = "step0_anchor_mean"

    def __init__(self) -> None:
        self._y_sc: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._lookup: SourceLookup | None = None
        self._global_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self._n_scored: int = 0

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> AnchorMeanModel:
        self._y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        self._n_scored = self._y_sc.shape[1]
        self._global_mean = np.nan_to_num(np.nanmean(self._y_sc, axis=0), nan=0.0)
        self._lookup = SourceLookup(meta_tr)
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")
        preds = np.empty((len(meta_query), self._n_scored), dtype=np.float64)
        for i, (t_line, gene) in enumerate(zip(meta_query["line"], meta_query["target_gene"])):
            target_line = str(t_line)
            rows = [
                row_idx
                for row_idx, src_line, _ in self._lookup.by_gene.get(str(gene), ())
                if src_line != target_line
            ]
            if not rows:
                preds[i] = self._global_mean
                continue
            sub = self._y_sc[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            summed = np.nansum(sub, axis=0)
            mean_vec = np.where(cnt > 0, summed / np.maximum(cnt, 1), self._global_mean)
            preds[i] = np.nan_to_num(mean_vec, nan=0.0)
        return preds


def _pairwise_cosine_matrix(
    y_sc: np.ndarray,
    lookup: SourceLookup,
    baseline_sim: dict[tuple[str, str], float],
) -> dict[tuple[str, str], float]:
    """Estimate cross-line similarity on shared training genes with baseline prior."""
    sim_out: dict[tuple[str, str], float] = {}
    gene_line_map: dict[str, dict[str, int]] = {}
    for gene, entries in lookup.by_gene.items():
        gene_line_map[gene] = {line: row_idx for row_idx, line, _ in entries}

    for target_line in SCORED_LINES:
        for src_line in ALL_LINES:
            if src_line == target_line:
                sim_out[(target_line, src_line)] = 1.0
                continue
            corrs: list[float] = []
            for line_map in gene_line_map.values():
                if target_line in line_map and src_line in line_map:
                    v_t = y_sc[line_map[target_line]]
                    v_s = y_sc[line_map[src_line]]
                    mask = (~np.isnan(v_t)) & (~np.isnan(v_s))
                    if np.sum(mask) >= 10:
                        vt = v_t[mask] - np.mean(v_t[mask])
                        vs = v_s[mask] - np.mean(v_s[mask])
                        denom = np.sqrt(np.dot(vt, vt) * np.dot(vs, vs))
                        if denom > 1e-12:
                            corrs.append(float(np.dot(vt, vs) / denom))
            prior = max(0.05, baseline_sim.get((target_line, src_line), 0.2))
            if len(corrs) >= 5:
                emp = float(np.mean(corrs))
                weight_emp = len(corrs) / (len(corrs) + 20.0)
                val = weight_emp * emp + (1.0 - weight_emp) * prior
            else:
                val = prior
            sim_out[(target_line, src_line)] = max(0.01, val)
    return sim_out


def _build_query_tensors(
    meta_query: pd.DataFrame,
    y_sc: np.ndarray,
    lookup: SourceLookup,
    line_rms: dict[str, float],
    line_prior: dict[str, np.ndarray],
    pair_sim: dict[tuple[str, str], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(N, 6, 500)`` source tensors once for vectorized prediction/tuning."""
    n_rows = len(meta_query)
    n_lines = len(ALL_LINES)
    n_scored = y_sc.shape[1]
    line_to_slot = {line: idx for idx, line in enumerate(ALL_LINES)}

    src_raw = np.zeros((n_rows, n_lines, n_scored), dtype=np.float64)
    src_norm = np.zeros((n_rows, n_lines, n_scored), dtype=np.float64)
    src_valid = np.zeros((n_rows, n_lines, n_scored), dtype=np.float64)
    src_sim = np.zeros((n_rows, n_lines), dtype=np.float64)
    src_nc = np.zeros((n_rows, n_lines), dtype=np.float64)
    priors = np.zeros((n_rows, n_scored), dtype=np.float64)

    for i, (t_line, gene) in enumerate(zip(meta_query["line"], meta_query["target_gene"])):
        target_line = str(t_line)
        target_gene = str(gene)
        if target_line in line_prior:
            priors[i] = line_prior[target_line]
        for row_idx, src_line, n_cells in lookup.by_gene.get(target_gene, ()):
            if src_line == target_line:
                continue
            slot = line_to_slot.get(src_line)
            if slot is None:
                continue
            vec = y_sc[row_idx]
            valid = ~np.isnan(vec)
            filled = np.where(valid, vec, 0.0)
            rms = max(line_rms.get(src_line, 1.0), 1e-6)
            src_raw[i, slot] = filled
            src_norm[i, slot] = filled / rms
            src_valid[i, slot] = valid.astype(np.float64)
            src_sim[i, slot] = pair_sim.get((target_line, src_line), 0.1)
            src_nc[i, slot] = n_cells

    return src_raw, src_norm, src_valid, src_sim, src_nc, priors


def _fast_masked_pearson_mean(
    y_true_mask: np.ndarray,
    y_true_c: np.ndarray,
    y_true_norm: np.ndarray,
    y_true_cnt: np.ndarray,
    preds: np.ndarray,
) -> float:
    """Vectorized mean entry-wise Pearson matching ``score_predictions`` exactly."""
    p_masked = np.where(y_true_mask, preds, 0.0)
    p_mean = np.sum(p_masked, axis=1, keepdims=True) / np.maximum(y_true_cnt, 1.0)[:, None]
    p_c = np.where(y_true_mask, p_masked - p_mean, 0.0)
    p_norm = np.sqrt(np.sum(p_c * p_c, axis=1))
    denom = y_true_norm * p_norm
    dots = np.sum(y_true_c * p_c, axis=1)
    valid_row = (y_true_cnt >= 2.0) & (denom > 1e-12)
    scores = np.where(valid_row, dots / np.maximum(denom, 1e-12), 0.0)
    return float(np.mean(scores))


class WeightedShrunkMeanModel:
    """Step 1: Source-only extra_line, n_cells-weighted, line-similarity shrunk mean.

    All hyperparameters ``(tau, power, normalize_source, prior_lam)`` are tuned strictly
    inside ``meta_tr`` via an internal 4-fold cross-line split over scored targets.
    """

    name = "step1_weighted_shrunk_mean"

    def __init__(
        self,
        tau_grid: tuple[float, ...] = (0.0, 25.0, 75.0),
        power_grid: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0),
        norm_grid: tuple[bool, ...] = (False, True),
        lam_grid: tuple[float, ...] = (0.0, 0.05),
        inner_seed: int = 123,
    ) -> None:
        self.tau_grid = tau_grid
        self.power_grid = power_grid
        self.norm_grid = norm_grid
        self.lam_grid = lam_grid
        self.inner_seed = inner_seed

        self.best_params_: dict[str, object] = {}
        self._y_sc: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._lookup: SourceLookup | None = None
        self._line_rms: dict[str, float] = {}
        self._line_prior: dict[str, np.ndarray] = {}
        self._pair_sim: dict[tuple[str, str], float] = {}

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> WeightedShrunkMeanModel:
        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        n_scored = y_sc.shape[1]
        baseline_sim = compute_line_baseline_similarity(context.baseline_df, context.gene_cols)
        gene_to_idx = {g: i for i, g in enumerate(context.scored_genes)}

        inner_folds = make_cross_line_folds(meta_tr, n_splits=4, seed=self.inner_seed)
        has_inner_val = bool(np.any(inner_folds >= 0))

        best_score = -np.inf
        best_cfg: tuple[float, float, bool, float] = (50.0, 2.0, True, 0.05)

        if has_inner_val:
            query_cols = ["id", "line", "target_gene", "target_symbol"]
            inner_cache = []
            for f_id in range(4):
                va_mask = inner_folds == f_id
                if not np.any(va_mask):
                    continue
                tr_mask = ~va_mask
                m_in_tr = meta_tr.loc[tr_mask].reset_index(drop=True)
                y_in_tr = y_sc[tr_mask]
                m_in_va = meta_tr.loc[va_mask, query_cols].reset_index(drop=True)
                y_in_va = y_sc[va_mask]

                in_lookup = SourceLookup(m_in_tr)
                in_rms = {
                    line: float(np.sqrt(np.nanmean(y_in_tr[rows] ** 2))) if rows else 1.0
                    for line, rows in in_lookup.line_rows.items()
                }
                in_prior = {
                    line: np.nan_to_num(np.nanmean(y_in_tr[rows], axis=0), nan=0.0)
                    if rows
                    else np.zeros(n_scored, dtype=np.float64)
                    for line, rows in in_lookup.line_rows.items()
                }
                in_sim = _pairwise_cosine_matrix(y_in_tr, in_lookup, baseline_sim)
                tensors = _build_query_tensors(
                    m_in_va, y_in_tr, in_lookup, in_rms, in_prior, in_sim
                )

                # Precompute masked, centered y_true arrays for exact vectorized Pearson.
                yt_mask = ~np.isnan(y_in_va)
                for r_idx, tg in enumerate(m_in_va["target_gene"]):
                    s_idx = gene_to_idx.get(str(tg))
                    if s_idx is not None:
                        yt_mask[r_idx, s_idx] = False
                yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
                yt_zero = np.where(yt_mask, y_in_va, 0.0)
                yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
                yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
                yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

                inner_cache.append((*tensors, yt_mask, yt_c, yt_norm, yt_cnt))

            # Accumulate fold scores for every grid config in one vectorized pass.
            scores_sum = np.zeros(
                (len(self.tau_grid), len(self.power_grid), len(self.norm_grid), len(self.lam_grid)),
                dtype=np.float64,
            )
            for (
                src_raw,
                src_norm,
                src_valid,
                src_sim,
                src_nc,
                priors,
                yt_mask,
                yt_c,
                yt_norm,
                yt_cnt,
            ) in inner_cache:
                has_src = src_nc > 0.0
                for ti, tau in enumerate(self.tau_grid):
                    rel = np.where(has_src, src_nc / (src_nc + tau), 0.0) if tau > 0.0 else has_src
                    for pi, power in enumerate(self.power_grid):
                        w2 = (src_sim ** power) * rel
                        den_base = np.einsum("ij,ijk->ik", w2, src_valid)
                        for ni, norm in enumerate(self.norm_grid):
                            src_mat = src_norm if norm else src_raw
                            num_base = np.einsum("ij,ijk->ik", w2, src_mat)
                            for li, lam in enumerate(self.lam_grid):
                                if lam > 0.0:
                                    preds = (num_base + lam * priors) / np.maximum(
                                        den_base + lam, 1e-12
                                    )
                                else:
                                    preds = np.where(
                                        den_base > 1e-12,
                                        num_base / np.maximum(den_base, 1e-12),
                                        priors,
                                    )
                                scores_sum[ti, pi, ni, li] += _fast_masked_pearson_mean(
                                    yt_mask, yt_c, yt_norm, yt_cnt, preds
                                )

            best_idx = np.unravel_index(int(np.argmax(scores_sum)), scores_sum.shape)
            best_score = float(scores_sum[best_idx] / max(len(inner_cache), 1))
            best_cfg = (
                self.tau_grid[best_idx[0]],
                self.power_grid[best_idx[1]],
                self.norm_grid[best_idx[2]],
                self.lam_grid[best_idx[3]],
            )

        tau_b, power_b, norm_b, lam_b = best_cfg
        self.best_params_ = {
            "tau": tau_b,
            "power": power_b,
            "normalize_source": norm_b,
            "prior_lam": lam_b,
            "inner_cv_pearson": best_score if has_inner_val else float("nan"),
        }

        self._y_sc = y_sc
        self._lookup = SourceLookup(meta_tr)
        self._line_rms = {
            line: float(np.sqrt(np.nanmean(y_sc[rows] ** 2))) if rows else 1.0
            for line, rows in self._lookup.line_rows.items()
        }
        self._line_prior = {
            line: np.nan_to_num(np.nanmean(y_sc[rows], axis=0), nan=0.0)
            if rows
            else np.zeros(n_scored, dtype=np.float64)
            for line, rows in self._lookup.line_rows.items()
        }
        self._pair_sim = _pairwise_cosine_matrix(y_sc, self._lookup, baseline_sim)
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        src_raw, src_norm, src_valid, src_sim, src_nc, priors = _build_query_tensors(
            meta_query,
            self._y_sc,
            self._lookup,
            self._line_rms,
            self._line_prior,
            self._pair_sim,
        )
        tau = float(self.best_params_["tau"])
        power = float(self.best_params_["power"])
        norm = bool(self.best_params_["normalize_source"])
        lam = float(self.best_params_["prior_lam"])

        has_src = src_nc > 0.0
        rel = np.where(has_src, src_nc / (src_nc + tau), 0.0) if tau > 0.0 else has_src
        w2 = (src_sim ** power) * rel
        den_base = np.einsum("ij,ijk->ik", w2, src_valid)
        num_base = np.einsum("ij,ijk->ik", w2, src_norm if norm else src_raw)

        if lam > 0.0:
            return (num_base + lam * priors) / np.maximum(den_base + lam, 1e-12)
        return np.where(
            den_base > 1e-12,
            num_base / np.maximum(den_base, 1e-12),
            priors,
        )

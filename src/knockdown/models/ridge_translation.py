"""Step 2: Multi-Output Ridge Cross-Line Translation using all 6,546 measured genes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from knockdown.data import SCORED_LINES
from knockdown.metrics import score_predictions
from knockdown.models.base import ALL_LINES, ModelContext, SourceLookup, impute_source_matrix
from knockdown.models.shrunk_mean import AnchorMeanModel, _fast_masked_pearson_mean


def _solve_dual_ridge_with_loo(
    x_src: np.ndarray,
    y_tgt: np.ndarray,
    weights: np.ndarray,
    alpha_grid: tuple[float, ...],
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit weighted multi-output dual Ridge and pick alpha via exact LOO Pearson.

    Returns ``(dual_coef, loo_preds_for_best_alpha, best_alpha, best_loo_pearson)``.
    Prediction for new rows ``x_new`` is ``x_new @ (x_src.T @ dual_coef)`` (or
    ``(x_new @ x_src.T) @ (sqrt_w[:, None] * dual_coef)``).
    We return ``coef_primal = x_src.T @ (sqrt_w[:, None] * dual_coef)`` of shape
    ``(n_features, n_targets)``? Wait: keeping ``W = x_src.T @ dual_scaled`` directly
    makes ``predict(x_new) = x_new @ W + bias`` exact and fast!
    """
    sqrt_w = np.sqrt(np.maximum(weights, 1e-8))

    # Weighted centering of X and Y (masking NaNs in Y via 1-step imputation).
    w_sum = float(np.sum(weights))
    x_mean = np.sum(weights[:, None] * x_src, axis=0) / w_sum
    x_c = x_src - x_mean[None, :]

    nan_y = np.isnan(y_tgt)
    y_valid_w = np.where(nan_y, 0.0, weights[:, None])
    y_col_den = np.maximum(np.sum(y_valid_w, axis=0), 1e-8)
    y_mean = np.sum(np.where(nan_y, 0.0, weights[:, None] * y_tgt), axis=0) / y_col_den
    y_filled = np.where(nan_y, y_mean[None, :], y_tgt)
    y_c = y_filled - y_mean[None, :]

    xw = sqrt_w[:, None] * x_c
    yw = sqrt_w[:, None] * y_c

    # Dual Gram matrix (n_samples x n_samples), where n_samples <= 1236 << 6546.
    gram = xw @ xw.T
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    qt_yw = evecs.T @ yw

    best_alpha = alpha_grid[0]
    best_pearson = -np.inf
    best_loo = np.zeros_like(y_tgt)
    best_dual_w = np.zeros_like(yw)

    # Precompute masked, centered y_tgt for vectorized LOO Pearson scoring.
    gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    yt_mask = ~nan_y
    for r_idx, tg in enumerate(target_genes):
        s_idx = gene_to_idx.get(tg)
        if s_idx is not None:
            yt_mask[r_idx, s_idx] = False
    yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
    yt_zero = np.where(yt_mask, y_tgt, 0.0)
    yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
    yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

    # Run fast exact LOO across alpha_grid.
    for alpha in alpha_grid:
        inv_eig = 1.0 / (evals + alpha)
        shrink = evals * inv_eig
        # Hat diagonal H_ii = sum_k evecs[i, k]^2 * shrink[k]
        h_diag = np.sum((evecs ** 2) * shrink[None, :], axis=1)
        h_denom = np.maximum(1.0 - h_diag, 1e-6)

        dual_w = evecs @ (inv_eig[:, None] * qt_yw)
        yw_hat = evecs @ (shrink[:, None] * qt_yw)

        # Unweight back to original Y scale for LOO predictions.
        loo_yw = yw - (yw - yw_hat) / h_denom[:, None]
        loo_y = loo_yw / sqrt_w[:, None] + y_mean[None, :]

        sc = _fast_masked_pearson_mean(yt_mask, yt_c, yt_norm, yt_cnt, loo_y)
        if sc > best_pearson:
            best_pearson = sc
            best_alpha = alpha
            best_loo = loo_y
            best_dual_w = dual_w

    # 1-step EM update for NaN target entries using best_loo, then refit at best_alpha.
    if np.any(nan_y):
        y_em = np.where(nan_y, best_loo, y_tgt)
        y_mean = np.sum(weights[:, None] * y_em, axis=0) / w_sum
        yw_em = sqrt_w[:, None] * (y_em - y_mean[None, :])
        inv_eig = 1.0 / (evals + best_alpha)
        best_dual_w = evecs @ (inv_eig[:, None] * (evecs.T @ yw_em))

    # Primal weight matrix (6546 x 500) and intercept (500,):
    # y_hat(x) = (x - x_mean) @ W + y_mean = x @ W + (y_mean - x_mean @ W)
    w_primal = xw.T @ best_dual_w
    bias = y_mean - x_mean @ w_primal
    return w_primal, bias, best_alpha, best_pearson, best_loo


class CrossLineRidgeModel:
    """Step 2: Multi-Output Pairwise Ridge (6,546 -> 500) blended with Step 1 anchor.

    - Uses all 6,546 measured genes as context inputs (NaNs imputed per source line).
    - Keeps ``extra_line`` rows (HCT116, HEK293T) strictly as source predictors ``X``.
    - Tunes per-pair regularization via exact LOO Pearson and learns per-target-line
      source combination weights strictly on LOO predictions inside ``meta_tr``.
    """

    name = "step2_cross_line_ridge"

    def __init__(
        self,
        alpha_grid: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
        tau_weight: float = 30.0,
        min_pair_genes: int = 40,
        anchor_blend_grid: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0),
    ) -> None:
        self.alpha_grid = alpha_grid
        self.tau_weight = tau_weight
        self.min_pair_genes = min_pair_genes
        self.anchor_blend_grid = anchor_blend_grid

        self._anchor = AnchorMeanModel()
        self._x_full: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._lookup: SourceLookup | None = None
        self._pair_weights: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._pair_blend_w: dict[tuple[str, str], float] = {}
        self._anchor_alpha: dict[str, float] = {}
        self._line_prior: dict[str, np.ndarray] = {}
        self._n_scored: int = 0
        self.pair_diagnostics_: dict[tuple[str, str], tuple[float, float, int]] = {}

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> CrossLineRidgeModel:
        self._anchor.fit(meta_tr, x_tr, context)

        # Impute missing values in 6,546 source features per source line (mean ~ 0).
        lookup = SourceLookup(meta_tr)
        x_imp = impute_source_matrix(x_tr, fill_values=0.0)
        for line, rows in lookup.line_rows.items():
            if not rows:
                continue
            sub = x_tr[rows]
            valid_counts = np.sum(~np.isnan(sub), axis=0)
            col_sums = np.nansum(sub, axis=0)
            col_means = np.where(valid_counts > 0, col_sums / np.maximum(valid_counts, 1), 0.0)
            nan_mask = np.isnan(sub)
            if np.any(nan_mask):
                x_imp[rows] = np.where(nan_mask, col_means[None, :], sub)

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        self._x_full = x_imp
        self._lookup = lookup
        self._n_scored = y_sc.shape[1]

        self._line_prior = {
            line: np.nan_to_num(np.nanmean(y_sc[rows], axis=0), nan=0.0)
            if rows
            else np.zeros(self._n_scored, dtype=np.float64)
            for line, rows in lookup.line_rows.items()
        }

        self._pair_weights = {}
        self._pair_blend_w = {}
        self.pair_diagnostics_ = {}

        # Store LOO predictions indexed by (target_line, row_idx_in_meta_tr) -> dict[src_line, pred]
        loo_store: dict[str, dict[int, dict[str, np.ndarray]]] = {
            line: {} for line in SCORED_LINES
        }

        scored_genes_list = list(context.scored_genes)

        for target_line in SCORED_LINES:
            for src_line in ALL_LINES:
                if src_line == target_line:
                    continue
                # Find training genes observed in both src_line and target_line.
                src_rows: list[int] = []
                tgt_rows: list[int] = []
                shared_genes: list[str] = []
                weights: list[float] = []

                for gene, entries in lookup.by_gene.items():
                    row_s = lookup.by_line_gene.get((src_line, gene))
                    row_t = lookup.by_line_gene.get((target_line, gene))
                    if row_s is None or row_t is None:
                        continue
                    nc_s = float(meta_tr.loc[row_s, "n_cells"])
                    nc_t = float(meta_tr.loc[row_t, "n_cells"])
                    rel = np.sqrt(
                        (nc_s / (nc_s + self.tau_weight))
                        * (nc_t / (nc_t + self.tau_weight))
                    )
                    src_rows.append(row_s)
                    tgt_rows.append(row_t)
                    shared_genes.append(gene)
                    weights.append(float(rel))

                if len(shared_genes) < self.min_pair_genes:
                    continue

                w_primal, bias, best_alpha, best_loo_p, loo_preds = _solve_dual_ridge_with_loo(
                    x_src=x_imp[src_rows],
                    y_tgt=y_sc[tgt_rows],
                    weights=np.asarray(weights, dtype=np.float64),
                    alpha_grid=self.alpha_grid,
                    target_genes=shared_genes,
                    scored_genes=scored_genes_list,
                )
                self._pair_weights[(target_line, src_line)] = (w_primal, bias)
                self.pair_diagnostics_[(target_line, src_line)] = (
                    best_alpha,
                    best_loo_p,
                    len(shared_genes),
                )
                # Weight each source translator by positive LOO correlation squared.
                self._pair_blend_w[(target_line, src_line)] = max(0.0, best_loo_p) ** 2

                for local_i, row_t in enumerate(tgt_rows):
                    loo_store[target_line].setdefault(row_t, {})[src_line] = loo_preds[local_i]

        # Tune blend between Step 2 pairwise Ridge ensemble and Step 1 anchor per target_line.
        anchor_all_tr = self._anchor.predict(
            meta_tr[["id", "line", "target_gene", "target_symbol"]]
        )
        for target_line in SCORED_LINES:
            row_dict = loo_store[target_line]
            if not row_dict:
                self._anchor_alpha[target_line] = 1.0
                continue
            eval_rows = sorted(row_dict.keys())
            ridge_mat = np.zeros((len(eval_rows), self._n_scored), dtype=np.float64)
            for idx_out, row_t in enumerate(eval_rows):
                num = np.zeros(self._n_scored, dtype=np.float64)
                den = 0.0
                for src_line, pred_vec in row_dict[row_t].items():
                    row_s = lookup.by_line_gene[(src_line, str(meta_tr.loc[row_t, "target_gene"]))]
                    nc_s = float(meta_tr.loc[row_s, "n_cells"])
                    rel_s = nc_s / (nc_s + self.tau_weight)
                    w = self._pair_blend_w.get((target_line, src_line), 0.0) * rel_s
                    if w > 0.0:
                        num += w * pred_vec
                        den += w
                ridge_mat[idx_out] = (
                    num / den if den > 1e-12 else anchor_all_tr[row_t]
                )

            anchor_mat = anchor_all_tr[eval_rows]
            y_eval = y_sc[eval_rows]
            eval_genes = meta_tr.loc[eval_rows, "target_gene"].tolist()

            best_blend = 0.3
            best_sc = -np.inf
            for alpha_anc in self.anchor_blend_grid:
                blended = (1.0 - alpha_anc) * ridge_mat + alpha_anc * anchor_mat
                sc = float(
                    score_predictions(
                        y_eval,
                        blended,
                        target_genes=eval_genes,
                        scored_genes=scored_genes_list,
                    )
                )
                if sc > best_sc:
                    best_sc = sc
                    best_blend = alpha_anc
            self._anchor_alpha[target_line] = best_blend

        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        anchor_preds = self._anchor.predict(meta_query)
        preds = np.empty((len(meta_query), self._n_scored), dtype=np.float64)

        for i, (t_line, gene) in enumerate(zip(meta_query["line"], meta_query["target_gene"])):
            target_line = str(t_line)
            target_gene = str(gene)
            entries = self._lookup.by_gene.get(target_gene, ())

            num = np.zeros(self._n_scored, dtype=np.float64)
            den = 0.0
            for row_idx, src_line, n_cells in entries:
                if src_line == target_line:
                    continue
                pair_model = self._pair_weights.get((target_line, src_line))
                if pair_model is None:
                    continue
                w_pair = self._pair_blend_w.get((target_line, src_line), 0.0)
                rel_s = n_cells / (n_cells + self.tau_weight)
                w = w_pair * rel_s
                if w <= 0.0:
                    continue
                w_primal, bias = pair_model
                pred_vec = self._x_full[row_idx] @ w_primal + bias
                num += w * pred_vec
                den += w

            if den > 1e-12:
                ridge_pred = num / den
                a_anc = self._anchor_alpha.get(target_line, 0.3)
                preds[i] = (1.0 - a_anc) * ridge_pred + a_anc * anchor_preds[i]
            else:
                preds[i] = anchor_preds[i]

        return preds

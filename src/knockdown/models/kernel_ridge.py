"""Step 5: Pairwise Non-Linear Bayesian Kernel GP with Precision-Weighted Product of Experts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from knockdown.data import SCORED_LINES
from knockdown.models.base import ALL_LINES, ModelContext, SourceLookup, impute_source_matrix
from knockdown.models.bayesian_gp import soft_row_normalize
from knockdown.models.shrunk_mean import AnchorMeanModel, _fast_masked_pearson_mean


def _fit_pair_kernel_gp(
    x_src: np.ndarray,
    y_tgt_raw: np.ndarray,
    y_tgt_norm: np.ndarray,
    weights: np.ndarray,
    lam_grid: tuple[float, ...],
    w_cos: float,
    rbf_gamma: float,
    target_genes: list[str],
    scored_genes: list[str],
    kernel_type: str = "cos_rbf",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit heteroscedastic GP for one (src -> tgt) pair via exact GP LOO."""
    xm = np.mean(x_src, axis=0, keepdims=True)
    xc = x_src - xm
    xu = xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-8)

    ym = np.mean(y_tgt_norm, axis=0, keepdims=True)
    yc = y_tgt_norm - ym

    cos_sim = xu @ xu.T
    if kernel_type == "sharp":
        dist = np.sqrt(np.maximum(2.0 - 2.0 * cos_sim, 0.0))
        k_mat = 0.35 * cos_sim + 0.35 * np.exp(-rbf_gamma * dist) + 0.30 * (cos_sim ** 2)
    else:
        sqd = np.maximum(2.0 - 2.0 * cos_sim, 0.0)
        k_mat = w_cos * cos_sim + (1.0 - w_cos) * np.exp(-rbf_gamma * sqd)

    noise_scale = 1.0 / np.maximum(weights, 0.15)
    noise_scale = noise_scale / float(np.mean(noise_scale))
    inv_sqrt_d = 1.0 / np.sqrt(noise_scale)
    k_white = (inv_sqrt_d[:, None] * k_mat) * inv_sqrt_d[None, :]
    evals, evecs = np.linalg.eigh(k_white)
    evals = np.maximum(evals, 0.0)
    qt_dy = evecs.T @ (inv_sqrt_d[:, None] * yc)

    gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    yt_mask = ~np.isnan(y_tgt_raw)
    for r_idx, tg in enumerate(target_genes):
        s_idx = gene_to_idx.get(tg)
        if s_idx is not None:
            yt_mask[r_idx, s_idx] = False
    yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
    yt_zero = np.where(yt_mask, y_tgt_raw, 0.0)
    yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
    yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

    best_lam = lam_grid[0]
    best_sc = -np.inf
    for lam in lam_grid:
        inv_eig = 1.0 / (evals + lam)
        alpha_cand = inv_sqrt_d[:, None] * (evecs @ (inv_eig[:, None] * qt_dy))
        k_inv_diag = (inv_sqrt_d ** 2) * np.sum((evecs ** 2) * inv_eig[None, :], axis=1)
        loo_y = yc - alpha_cand / np.maximum(k_inv_diag[:, None], 1e-8) + ym
        sc = _fast_masked_pearson_mean(yt_mask, yt_c, yt_norm, yt_cnt, loo_y)
        if sc > best_sc:
            best_sc = sc
            best_lam = lam

    k_reg = k_mat + np.diag(best_lam * noise_scale)
    chol = np.linalg.cholesky(k_reg)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, yc))
    return xm, xu, ym, chol, alpha, best_lam, best_sc


class BayesianPairwiseKernelGPModel:
    """Step 5: Pairwise Non-Linear Cosine+RBF GPs combined via Bayesian Precision PoE.

    Each ordered pair ``(src_line -> target_line)`` fits a heteroscedastic Cosine+RBF GP
    on soft-row-normalized Pearson-aligned targets. At inference, each source line
    contributes both its posterior mean and its exact epistemic + ``n_cells`` aleatoric
    variance, combined by precision-weighted Gaussian Product of Experts.
    """

    name = "step5_pairwise_kernel_gp"

    def __init__(
        self,
        lam_grid: tuple[float, ...] = (0.15, 0.35, 0.7, 1.5, 3.0),
        w_cos: float = 0.45,
        rbf_gamma: float = 0.6,
        tau_weight: float = 30.0,
        eps_quantile: float = 0.5,
        min_pair_genes: int = 40,
        kernel_type: str = "cos_rbf",
    ) -> None:
        self.lam_grid = lam_grid
        self.w_cos = w_cos
        self.rbf_gamma = rbf_gamma
        self.tau_weight = tau_weight
        self.eps_quantile = eps_quantile
        self.min_pair_genes = min_pair_genes
        self.kernel_type = kernel_type

        self._anchor = AnchorMeanModel()
        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._pair_state: dict[
            tuple[str, str],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float],
        ] = {}
        self._n_scored: int = 0
        self.last_pred_var_: np.ndarray = np.zeros(0, dtype=np.float64)

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> BayesianPairwiseKernelGPModel:
        self._anchor.fit(meta_tr, x_tr, context)
        lookup = SourceLookup(meta_tr)
        x_imp = impute_source_matrix(x_tr, fill_values=0.0)
        for line, rows in lookup.line_rows.items():
            if not rows:
                continue
            sub = x_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                x_imp[rows] = np.where(nan_m, col_m[None, :], sub)

        # Soft row-normalize source profiles per line so RBF distances are noise-stabilized.
        x_norm = np.zeros_like(x_imp)
        for line, rows in lookup.line_rows.items():
            if not rows:
                continue
            xn_l, _ = soft_row_normalize(x_imp[rows], eps_quantile=self.eps_quantile)
            x_norm[rows] = xn_l

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        y_sc_norm = np.zeros_like(y_sc)
        for line, rows in lookup.line_rows.items():
            if not rows:
                continue
            yn_l, _ = soft_row_normalize(y_sc[rows], eps_quantile=self.eps_quantile)
            y_sc_norm[rows] = yn_l

        self._lookup = lookup
        self._x_imp = x_norm
        self._n_scored = y_sc.shape[1]
        self._pair_state = {}
        scored_genes_list = list(context.scored_genes)

        for target_line in SCORED_LINES:
            for src_line in ALL_LINES:
                if src_line == target_line:
                    continue
                s_rows: list[int] = []
                t_rows: list[int] = []
                genes: list[str] = []
                weights: list[float] = []
                for g in lookup.by_gene:
                    rs = lookup.by_line_gene.get((src_line, g))
                    rt = lookup.by_line_gene.get((target_line, g))
                    if rs is None or rt is None:
                        continue
                    ncs = float(meta_tr.loc[rs, "n_cells"])
                    nct = float(meta_tr.loc[rt, "n_cells"])
                    rel = np.sqrt(
                        (ncs / (ncs + self.tau_weight)) * (nct / (nct + self.tau_weight))
                    )
                    s_rows.append(rs)
                    t_rows.append(rt)
                    genes.append(g)
                    weights.append(float(rel))

                if len(genes) < self.min_pair_genes:
                    continue

                state = _fit_pair_kernel_gp(
                    x_src=x_norm[s_rows],
                    y_tgt_raw=y_sc[t_rows],
                    y_tgt_norm=y_sc_norm[t_rows],
                    weights=np.asarray(weights, dtype=np.float64),
                    lam_grid=self.lam_grid,
                    w_cos=self.w_cos,
                    rbf_gamma=self.rbf_gamma,
                    target_genes=genes,
                    scored_genes=scored_genes_list,
                    kernel_type=self.kernel_type,
                )
                self._pair_state[(target_line, src_line)] = state

        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        n_q = len(meta_query)
        num = np.zeros((n_q, self._n_scored), dtype=np.float64)
        prec_sum = np.zeros(n_q, dtype=np.float64)

        q_lines = meta_query["line"].to_numpy()
        q_genes = meta_query["target_gene"].tolist()

        for target_line in SCORED_LINES:
            t_idx = np.where(q_lines == target_line)[0]
            if len(t_idx) == 0:
                continue
            for src_line in ALL_LINES:
                if src_line == target_line:
                    continue
                state = self._pair_state.get((target_line, src_line))
                if state is None:
                    continue
                xm, xu, ym, chol, alpha, best_lam, loo_p = state
                pair_skill = max(0.0, loo_p) ** 2
                if pair_skill <= 1e-6:
                    continue

                q_local: list[int] = []
                q_src: list[int] = []
                q_nc: list[float] = []
                for idx_global in t_idx:
                    rs = self._lookup.by_line_gene.get((src_line, str(q_genes[idx_global])))
                    if rs is not None:
                        q_local.append(int(idx_global))
                        q_src.append(rs)
                        # Lookup n_cells from by_gene list
                        nc_val = 50.0
                        for r_i, s_l, nc in self._lookup.by_gene.get(str(q_genes[idx_global]), ()):
                            if r_i == rs:
                                nc_val = nc
                                break
                        q_nc.append(nc_val)
                if not q_local:
                    continue

                xq_c = self._x_imp[q_src] - xm
                xq_u = xq_c / np.maximum(np.linalg.norm(xq_c, axis=1, keepdims=True), 1e-8)
                cos_q = xq_u @ xu.T
                if self.kernel_type == "sharp":
                    dist_q = np.sqrt(np.maximum(2.0 - 2.0 * cos_q, 0.0))
                    k_q = (
                        0.35 * cos_q
                        + 0.35 * np.exp(-self.rbf_gamma * dist_q)
                        + 0.30 * (cos_q ** 2)
                    )
                else:
                    sqd_q = np.maximum(2.0 - 2.0 * cos_q, 0.0)
                    k_q = self.w_cos * cos_q + (1.0 - self.w_cos) * np.exp(
                        -self.rbf_gamma * sqd_q
                    )
                mu_q = k_q @ alpha + ym

                # Exact epistemic + aleatoric predictive variance for Bayesian PoE weighting.
                v = np.linalg.solve(chol, k_q.T)
                epistemic_var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-4)
                nc_arr = np.asarray(q_nc, dtype=np.float64)
                aleatoric_var = best_lam / np.maximum(nc_arr / (nc_arr + self.tau_weight), 0.15)
                prec = pair_skill / (epistemic_var + aleatoric_var)

                num[q_local] += prec[:, None] * mu_q
                prec_sum[q_local] += prec

        preds = np.empty((n_q, self._n_scored), dtype=np.float64)
        valid = prec_sum > 1e-12
        preds[valid] = num[valid] / prec_sum[valid, None]
        if not np.all(valid):
            anchor_p = self._anchor.predict(meta_query.loc[~valid].reset_index(drop=True))
            preds[~valid] = anchor_p

        self.last_pred_var_ = np.where(valid, 1.0 / np.maximum(prec_sum, 1e-8), 1.0)
        return preds


class SharpPairwiseKernelGPModel(BayesianPairwiseKernelGPModel):
    """Step 10: Pairwise Sharp-Kernel GP (Laplace + Cosine + Quadratic Poly) + PoE."""

    name = "step10_sharp_pairwise_gp"

    def __init__(self) -> None:
        super().__init__(
            lam_grid=(0.15, 0.30, 0.50, 0.80, 1.50),
            rbf_gamma=1.2,
            kernel_type="sharp",
        )

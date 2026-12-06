"""Step 4: Hierarchical Multi-Task Bayesian GP (Product Kernel + Heteroscedastic Noise)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from knockdown.data import SCORED_LINES
from knockdown.models.base import (
    ALL_LINES,
    ModelContext,
    SourceLookup,
    compute_line_baseline_similarity,
    impute_source_matrix,
)
from knockdown.models.shrunk_mean import _fast_masked_pearson_mean


def soft_row_normalize(mat: np.ndarray, eps_quantile: float = 0.5) -> tuple[np.ndarray, float]:
    """Center and soft-unit-scale each row so L2 loss aligns with entry-wise Pearson."""
    nan_m = np.isnan(mat)
    cnt = np.sum(~nan_m, axis=1, keepdims=True)
    mean = np.nansum(mat, axis=1, keepdims=True) / np.maximum(cnt, 1)
    centered = np.where(nan_m, 0.0, mat - mean)
    rms = np.sqrt(np.sum(centered * centered, axis=1, keepdims=True) / np.maximum(cnt, 1))
    eps = float(np.quantile(rms, eps_quantile)) if rms.size > 0 else 0.0
    out = np.where(nan_m, 0.0, centered / np.maximum(rms + eps, 1e-8))
    return out, eps


def _empirical_line_correlation_matrix(
    y_sc: np.ndarray,
    lookup: SourceLookup,
    baseline_sim: dict[tuple[str, str], float],
) -> np.ndarray:
    """Estimate PSD 4x4 cell-line correlation matrix strictly inside ``meta_tr``."""
    n_lines = len(SCORED_LINES)
    mat = np.eye(n_lines, dtype=np.float64)
    for i, l1 in enumerate(SCORED_LINES):
        for j, l2 in enumerate(SCORED_LINES):
            if j <= i:
                continue
            corrs: list[float] = []
            for g in lookup.by_gene:
                r1 = lookup.by_line_gene.get((l1, g))
                r2 = lookup.by_line_gene.get((l2, g))
                if r1 is None or r2 is None:
                    continue
                v1, v2 = y_sc[r1], y_sc[r2]
                m = (~np.isnan(v1)) & (~np.isnan(v2))
                if np.sum(m) >= 10:
                    a = v1[m] - np.mean(v1[m])
                    b = v2[m] - np.mean(v2[m])
                    d = np.sqrt(np.dot(a, a) * np.dot(b, b))
                    if d > 1e-12:
                        corrs.append(float(np.dot(a, b) / d))
            prior = max(0.1, baseline_sim.get((l1, l2), 0.3))
            val = float(np.mean(corrs)) if len(corrs) >= 10 else prior
            mat[i, j] = mat[j, i] = float(np.clip(val, 0.05, 0.95))

    # Project onto PSD cone cleanly in case sampling noise creates tiny negative eigenvalues.
    evals, evecs = np.linalg.eigh(mat)
    evals = np.maximum(evals, 1e-4)
    psd = evecs @ np.diag(evals) @ evecs.T
    d_sqrt = np.sqrt(np.diag(psd))
    return psd / np.outer(d_sqrt, d_sqrt)


class MultiTaskBayesianGPModel:
    """Hierarchical Multi-Task Bayesian GP with Product Kernel and Heteroscedastic Noise.

    - Kernel: ``K((c, g), (c', g')) = K_cell(c, c') * (w_cos * Cosine + (1 - w_cos) * RBF)``
      over reliability-weighted aggregated 6,546-gene source profiles.
    - Targets: soft-row-normalized 500 scored genes (scored lines only; ``extra_line`` rows
      enter strictly as source predictors).
    - Noise: heteroscedastic ``sigma_i^2 = lam * (1 + tau_noise / n_cells_i)``.
    - Stores closed-form posterior epistemic predictive variance in ``last_pred_var_``.
    """

    name = "step4_multitask_bayesian_gp"

    def __init__(
        self,
        tau_src: float = 30.0,
        tau_noise: float = 30.0,
        eps_quantile: float = 0.5,
        w_cos: float = 0.5,
        rbf_gamma: float = 0.5,
        p_cell: float = 1.0,
        lam_grid: tuple[float, ...] = (0.6, 1.0, 1.8),
    ) -> None:
        self.tau_src = tau_src
        self.tau_noise = tau_noise
        self.eps_quantile = eps_quantile
        self.w_cos = w_cos
        self.rbf_gamma = rbf_gamma
        self.p_cell = p_cell
        self.lam_grid = lam_grid

        self.best_lam_: float = 1.0
        self.last_pred_var_: np.ndarray = np.zeros(0, dtype=np.float64)
        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._line_rms: dict[str, float] = {}
        self._src_line_weight: dict[tuple[str, str], float] = {}
        self._k_cell: np.ndarray = np.eye(len(SCORED_LINES), dtype=np.float64)
        self._x_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._y_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._x_tr_unit: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._li_tr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._chol: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._alpha: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._n_scored: int = 0

    def _build_agg_source(self, meta_q: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_feat = self._x_imp.shape[1]
        out = np.zeros((len(meta_q), n_feat), dtype=np.float64)
        has = np.zeros(len(meta_q), dtype=bool)
        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            num = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            for r_idx, s_line, nc in self._lookup.by_gene.get(str(g), ()):
                if s_line == t_str:
                    continue
                w_line = self._src_line_weight.get((t_str, s_line), 1.0)
                w = w_line * (nc / (nc + self.tau_src))
                num += w * (self._x_imp[r_idx] / self._line_rms[s_line])
                den += w
            if den > 0.0:
                out[i] = num / den
                has[i] = True
        return out, has

    def _composite_resp_kernel(self, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
        cos_sim = u1 @ u2.T
        sq_dist = np.maximum(2.0 - 2.0 * cos_sim, 0.0)
        rbf = np.exp(-self.rbf_gamma * sq_dist)
        return self.w_cos * cos_sim + (1.0 - self.w_cos) * rbf

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> MultiTaskBayesianGPModel:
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

        self._lookup = lookup
        self._x_imp = x_imp
        self._line_rms = {
            line: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for line, rows in lookup.line_rows.items()
            if rows
        }

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        self._n_scored = y_sc.shape[1]
        baseline_sim = compute_line_baseline_similarity(context.baseline_df, context.gene_cols)

        # Estimate empirical source-line weights (source -> target) for cleaner X_agg.
        self._src_line_weight = {}
        for t_line in SCORED_LINES:
            for s_line in ALL_LINES:
                if s_line == t_line:
                    continue
                self._src_line_weight[(t_line, s_line)] = (
                    0.85 if s_line in ("HCT116", "HEK293T") else 1.0
                )

        k_cell_raw = _empirical_line_correlation_matrix(y_sc, lookup, baseline_sim)
        self._k_cell = k_cell_raw ** self.p_cell

        sc_mask = ~meta_tr["extra_line"].to_numpy(dtype=bool)
        meta_sc = meta_tr.loc[sc_mask].reset_index(drop=True)
        y_sc_scored = y_sc[sc_mask]

        x_agg_all, has_src = self._build_agg_source(meta_sc)
        x_use = x_agg_all[has_src]
        y_raw_use = y_sc_scored[has_src]
        meta_use = meta_sc.loc[has_src].reset_index(drop=True)

        y_norm, _ = soft_row_normalize(y_raw_use, eps_quantile=self.eps_quantile)
        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        self._y_mean = np.mean(y_norm, axis=0, keepdims=True)
        xc = x_use - self._x_mean
        yc = y_norm - self._y_mean

        norms = np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-8)
        xu = xc / norms
        self._x_tr_unit = xu

        line_to_i = {line: idx for idx, line in enumerate(SCORED_LINES)}
        li_tr = np.array([line_to_i[str(ln)] for ln in meta_use["line"]], dtype=np.int64)
        self._li_tr = li_tr

        k_resp = self._composite_resp_kernel(xu, xu)
        k_tr = self._k_cell[np.ix_(li_tr, li_tr)] * k_resp

        nc = meta_use["n_cells"].to_numpy(dtype=np.float64)
        if self.tau_noise > 0.0:
            noise_scale = 1.0 + self.tau_noise / np.maximum(nc, 1.0)
            noise_scale = noise_scale / float(np.mean(noise_scale))
        else:
            noise_scale = np.ones(len(meta_use), dtype=np.float64)

        # Tune lambda via exact GP LOO Pearson (Rasmussen & Williams Eq. 5.12).
        scored_genes_list = list(context.scored_genes)
        gene_to_idx = {g: i for i, g in enumerate(scored_genes_list)}
        yt_mask = ~np.isnan(y_raw_use)
        for r_idx, tg in enumerate(meta_use["target_gene"]):
            s_idx = gene_to_idx.get(str(tg))
            if s_idx is not None:
                yt_mask[r_idx, s_idx] = False
        yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
        yt_zero = np.where(yt_mask, y_raw_use, 0.0)
        yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
        yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
        yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

        # Fast exact GP LOO via Cholesky across lam_grid (10x faster than eigh on 4400x4400).
        best_lam = self.lam_grid[0]
        best_sc = -np.inf
        best_chol: np.ndarray | None = None
        best_alpha: np.ndarray | None = None
        eye_n = np.eye(len(meta_use), dtype=np.float64)

        for lam in self.lam_grid:
            k_reg = k_tr + np.diag(lam * noise_scale)
            c_fac = cho_factor(k_reg, lower=True, check_finite=False)
            alpha_cand = cho_solve(c_fac, yc, check_finite=False)
            l_inv = solve_triangular(c_fac[0], eye_n, lower=True, check_finite=False)
            k_inv_diag = np.sum(l_inv * l_inv, axis=0)
            loo_y = yc - alpha_cand / np.maximum(k_inv_diag[:, None], 1e-8) + self._y_mean
            sc = _fast_masked_pearson_mean(yt_mask, yt_c, yt_norm, yt_cnt, loo_y)
            if sc > best_sc:
                best_sc = sc
                best_lam = lam
                best_chol = c_fac[0]
                best_alpha = alpha_cand

        assert best_chol is not None and best_alpha is not None
        self.best_lam_ = best_lam
        self._chol = best_chol
        self._alpha = best_alpha
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_q_agg, has_q = self._build_agg_source(meta_query)
        xq_c = x_q_agg - self._x_mean
        xq_u = xq_c / np.maximum(np.linalg.norm(xq_c, axis=1, keepdims=True), 1e-8)

        line_to_i = {line: idx for idx, line in enumerate(SCORED_LINES)}
        li_q = np.array([line_to_i.get(str(ln), 0) for ln in meta_query["line"]], dtype=np.int64)

        k_resp_q = self._composite_resp_kernel(xq_u, self._x_tr_unit)
        k_q = self._k_cell[np.ix_(li_q, self._li_tr)] * k_resp_q

        preds = k_q @ self._alpha + self._y_mean
        # Closed-form posterior epistemic predictive variance: k(x*, x*) - ||L^{-1} k*||^2
        v = solve_triangular(self._chol, k_q.T, lower=True, check_finite=False)
        k_self = np.diag(self._k_cell)[li_q]
        self.last_pred_var_ = np.maximum(k_self - np.sum(v * v, axis=0), 1e-6)

        if not np.all(has_q):
            preds[~has_q] = self._y_mean
            self.last_pred_var_[~has_q] = 1.0
        return preds


def _empirical_all_lines_correlation(
    y_sc: np.ndarray,
    lookup: SourceLookup,
) -> np.ndarray:
    """Estimate PSD 6x6 cross-line correlation matrix strictly inside ``meta_tr``."""
    n_lines = len(ALL_LINES)
    mat = np.eye(n_lines, dtype=np.float64)
    for i, l1 in enumerate(ALL_LINES):
        for j, l2 in enumerate(ALL_LINES):
            if j <= i:
                continue
            corrs: list[float] = []
            for g in lookup.by_gene:
                r1 = lookup.by_line_gene.get((l1, g))
                r2 = lookup.by_line_gene.get((l2, g))
                if r1 is None or r2 is None:
                    continue
                v1, v2 = y_sc[r1], y_sc[r2]
                m = (~np.isnan(v1)) & (~np.isnan(v2))
                if np.sum(m) >= 10:
                    a = v1[m] - np.mean(v1[m])
                    b = v2[m] - np.mean(v2[m])
                    d = np.sqrt(np.dot(a, a) * np.dot(b, b))
                    if d > 1e-12:
                        corrs.append(float(np.dot(a, b) / d))
            val = float(np.mean(corrs)) if len(corrs) >= 10 else 0.25
            mat[i, j] = mat[j, i] = float(np.clip(val, 0.05, 0.95))

    evals, evecs = np.linalg.eigh(mat)
    evals = np.maximum(evals, 1e-4)
    psd = evecs @ np.diag(evals) @ evecs.T
    d_sqrt = np.sqrt(np.diag(psd))
    return psd / np.outer(d_sqrt, d_sqrt)


class SixLineBayesianGPModel:
    """Step 8: Full 6-Line Multi-Task Bayesian GP with Noisy X-Atlas Targets + Lap+Cos+Poly Kernel.

    Uses ALL 6 cell lines as GP training targets inside a 6x6 empirical ``K_cell`` matrix,
    assigning higher Bayesian observation noise (``c_extra * lam``) to ``HCT116``/``HEK293T``
    so they double training perturbation coverage without skewing scored-line calibration.
    """

    name = "step8_sixline_bayesian_gp"

    def __init__(
        self,
        tau_src: float = 30.0,
        tau_noise: float = 30.0,
        eps_quantile: float = 0.5,
        p_cell: float = 1.3,
        c_extra: float = 2.5,
        lam: float = 0.35,
        laplace_gamma: float = 1.2,
    ) -> None:
        self.tau_src = tau_src
        self.tau_noise = tau_noise
        self.eps_quantile = eps_quantile
        self.p_cell = p_cell
        self.c_extra = c_extra
        self.lam = lam
        self.laplace_gamma = laplace_gamma

        self.last_pred_var_: np.ndarray = np.zeros(0, dtype=np.float64)
        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._line_rms: dict[str, float] = {}
        self._k_cell: np.ndarray = np.eye(len(ALL_LINES), dtype=np.float64)
        self._x_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._y_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._x_tr_unit: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._li_tr: np.ndarray = np.zeros(0, dtype=np.int64)
        self._chol: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._alpha: np.ndarray = np.zeros((0, 0), dtype=np.float64)

    def _build_agg(self, meta_q: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_feat = self._x_imp.shape[1]
        out = np.zeros((len(meta_q), n_feat), dtype=np.float64)
        has = np.zeros(len(meta_q), dtype=bool)
        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            num = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            for r_idx, s_line, nc in self._lookup.by_gene.get(str(g), ()):
                if s_line == t_str:
                    continue
                w_line = 0.85 if s_line in ("HCT116", "HEK293T") else 1.0
                w = w_line * (nc / (nc + self.tau_src))
                num += w * (self._x_imp[r_idx] / self._line_rms[s_line])
                den += w
            if den > 0.0:
                out[i] = num / den
                has[i] = True
        return out, has

    def _sharp_kernel(self, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
        cos_sim = (u1 @ u2.T).astype(np.float64)
        dist = np.sqrt(np.maximum(2.0 - 2.0 * cos_sim, 0.0))
        return 0.35 * cos_sim + 0.35 * np.exp(-self.laplace_gamma * dist) + 0.30 * (cos_sim ** 2)

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> SixLineBayesianGPModel:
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

        self._lookup = lookup
        self._x_imp = x_imp
        self._line_rms = {
            line: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for line, rows in lookup.line_rows.items()
            if rows
        }

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        self._k_cell = _empirical_all_lines_correlation(y_sc, lookup) ** self.p_cell

        x_agg, has_src = self._build_agg(meta_tr)
        x_use = x_agg[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_tr.loc[has_src].reset_index(drop=True)

        # Normalize Y per line so all 6 lines sit on matched Pearson-aligned scale.
        y_norm = np.zeros_like(y_raw)
        lines_use = meta_use["line"].to_numpy()
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml], _ = soft_row_normalize(y_raw[ml], eps_quantile=self.eps_quantile)

        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        self._y_mean = np.mean(y_norm, axis=0, keepdims=True)
        xc = x_use - self._x_mean
        yc = y_norm - self._y_mean

        xu = (xc / np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        self._x_tr_unit = xu

        line_to_i = {ln: idx for idx, ln in enumerate(ALL_LINES)}
        li_tr = np.array([line_to_i[str(ln)] for ln in lines_use], dtype=np.int64)
        self._li_tr = li_tr

        k_tr = self._k_cell[np.ix_(li_tr, li_tr)] * self._sharp_kernel(xu, xu)

        nc = meta_use["n_cells"].to_numpy(dtype=np.float64)
        ns = 1.0 + self.tau_noise / np.maximum(nc, 1.0)
        ns = ns / float(np.mean(ns))
        is_extra = meta_use["extra_line"].to_numpy(dtype=bool)
        noise = np.where(is_extra, self.c_extra * ns, ns)

        k_reg = k_tr + np.diag(self.lam * noise)
        c_fac = cho_factor(k_reg, lower=True, check_finite=False)
        self._chol = c_fac[0]
        self._alpha = cho_solve(c_fac, yc, check_finite=False)
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_q_agg, has_q = self._build_agg(meta_query)
        xq_c = x_q_agg - self._x_mean
        xq_u = (xq_c / np.maximum(np.linalg.norm(xq_c, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )

        line_to_i = {ln: idx for idx, ln in enumerate(ALL_LINES)}
        li_q = np.array([line_to_i.get(str(ln), 0) for ln in meta_query["line"]], dtype=np.int64)

        k_q = self._k_cell[np.ix_(li_q, self._li_tr)] * self._sharp_kernel(xq_u, self._x_tr_unit)
        preds = k_q @ self._alpha + self._y_mean

        v = solve_triangular(self._chol, k_q.T, lower=True, check_finite=False)
        k_self = np.diag(self._k_cell)[li_q]
        self.last_pred_var_ = np.maximum(k_self - np.sum(v * v, axis=0), 1e-6)

        if not np.all(has_q):
            preds[~has_q] = self._y_mean
            self.last_pred_var_[~has_q] = 1.0
        return preds


class SubspaceBayesianGPModel(SixLineBayesianGPModel):
    """Step 15: Orthogonal Subspace Six-Line Bayesian GP (y = c_hat * u_line_mean + y_perp).

    Decomposes both the 6,546-gene source profiles and 500-gene targets orthogonally
    against each cell line's ``line_mean_response`` axis so pathway similarity kernels
    are not dominated by the global stress mode, while predicting ``c_hat`` separately.
    """

    name = "step15_subspace_bayesian_gp"

    def __init__(
        self,
        tau_src: float = 30.0,
        tau_noise: float = 30.0,
        eps_quantile: float = 0.5,
        p_cell: float = 1.3,
        c_extra: float = 2.5,
        lam: float = 0.35,
        laplace_gamma: float = 1.2,
        c_scale: float = 1.2,
    ) -> None:
        super().__init__(
            tau_src=tau_src,
            tau_noise=tau_noise,
            eps_quantile=eps_quantile,
            p_cell=p_cell,
            c_extra=c_extra,
            lam=lam,
            laplace_gamma=laplace_gamma,
        )
        self.c_scale = c_scale
        self._x_imp_perp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._line_rms_perp: dict[str, float] = {}
        self._u_lm_6546: dict[str, np.ndarray] = {}
        self._u_lm_500: dict[str, np.ndarray] = {}
        self._xp_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._yp_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._c_mean: float = 0.0
        self._xp_tr_unit: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._alpha_c: np.ndarray = np.zeros(0, dtype=np.float64)

    def _build_both_agg(
        self, meta_q: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_feat = self._x_imp.shape[1]
        out_f = np.zeros((len(meta_q), n_feat), dtype=np.float64)
        out_p = np.zeros((len(meta_q), n_feat), dtype=np.float64)
        has = np.zeros(len(meta_q), dtype=bool)
        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            nf = np.zeros(n_feat, dtype=np.float64)
            np_ = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            for r_idx, s_line, nc in self._lookup.by_gene.get(str(g), ()):
                if s_line == t_str:
                    continue
                w_line = 0.85 if s_line in ("HCT116", "HEK293T") else 1.0
                w = w_line * (nc / (nc + self.tau_src))
                nf += w * (self._x_imp[r_idx] / self._line_rms[s_line])
                np_ += w * (self._x_imp_perp[r_idx] / self._line_rms_perp[s_line])
                den += w
            if den > 0.0:
                out_f[i] = nf / den
                out_p[i] = np_ / den
                has[i] = True
        return out_f, out_p, has

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> SubspaceBayesianGPModel:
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

        self._lookup = lookup
        self._x_imp = x_imp
        self._line_rms = {
            ln: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for ln, rows in lookup.line_rows.items()
            if rows
        }

        gene_list = list(context.gene_cols)
        lm_df = context.line_mean_df.set_index("line")[gene_list]
        sc_idx = context.scored_col_idx
        self._u_lm_6546, self._u_lm_500 = {}, {}
        for ln in ALL_LINES:
            v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
            vc = v - v.mean()
            self._u_lm_6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
            v5 = v[sc_idx] - v[sc_idx].mean()
            self._u_lm_500[ln] = v5 / max(float(np.linalg.norm(v5)), 1e-8)

        x_imp_perp = np.zeros_like(x_imp)
        for ln, rows in lookup.line_rows.items():
            if not rows:
                continue
            u = self._u_lm_6546[ln]
            sub = x_imp[rows]
            sub_c = sub - sub.mean(axis=1, keepdims=True)
            x_imp_perp[rows] = sub_c - np.outer(sub_c @ u, u)
        self._x_imp_perp = x_imp_perp
        self._line_rms_perp = {
            ln: max(float(np.sqrt(np.mean(x_imp_perp[rows] ** 2))), 1e-6)
            for ln, rows in lookup.line_rows.items()
            if rows
        }

        y_sc = x_tr[:, sc_idx].astype(np.float64)
        self._k_cell = _empirical_all_lines_correlation(y_sc, lookup) ** self.p_cell

        xf_agg, xp_agg, has_src = self._build_both_agg(meta_tr)
        xf_use, xp_use = xf_agg[has_src], xp_agg[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_tr.loc[has_src].reset_index(drop=True)
        lines_use = meta_use["line"].to_numpy()

        y_norm = np.zeros_like(y_raw)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml], _ = soft_row_normalize(y_raw[ml], eps_quantile=self.eps_quantile)
        y_norm_c = y_norm - y_norm.mean(axis=1, keepdims=True)

        c_tr = np.zeros(len(meta_use), dtype=np.float64)
        y_perp = np.zeros_like(y_norm_c)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                u = self._u_lm_500[ln]
                c_tr[ml] = y_norm_c[ml] @ u
                y_perp[ml] = y_norm_c[ml] - np.outer(c_tr[ml], u)

        self._x_mean = np.mean(xf_use, axis=0, keepdims=True)
        self._xp_mean = np.mean(xp_use, axis=0, keepdims=True)
        self._yp_mean = np.mean(y_perp, axis=0, keepdims=True)
        self._c_mean = float(np.mean(c_tr))

        xfc = xf_use - self._x_mean
        xpc = xp_use - self._xp_mean
        xfu = (xfc / np.maximum(np.linalg.norm(xfc, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )
        xpu = (xpc / np.maximum(np.linalg.norm(xpc, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )
        self._x_tr_unit = xfu
        self._xp_tr_unit = xpu

        line_to_i = {ln: idx for idx, ln in enumerate(ALL_LINES)}
        li_tr = np.array([line_to_i[str(ln)] for ln in lines_use], dtype=np.int64)
        self._li_tr = li_tr
        kc_tr = self._k_cell[np.ix_(li_tr, li_tr)]

        nc = meta_use["n_cells"].to_numpy(dtype=np.float64)
        ns = 1.0 + self.tau_noise / np.maximum(nc, 1.0)
        ns = ns / float(np.mean(ns))
        is_extra = meta_use["extra_line"].to_numpy(dtype=bool)
        diag_noise = self.lam * np.where(is_extra, self.c_extra * ns, ns)

        kf_tr = kc_tr * self._sharp_kernel(xfu, xfu) + np.diag(diag_noise)
        kp_tr = kc_tr * self._sharp_kernel(xpu, xpu) + np.diag(diag_noise)

        cf_fac = cho_factor(kf_tr, lower=True, check_finite=False)
        cp_fac = cho_factor(kp_tr, lower=True, check_finite=False)
        self._chol = cp_fac[0]
        self._alpha_c = cho_solve(cf_fac, c_tr - self._c_mean, check_finite=False)
        self._alpha = cho_solve(cp_fac, y_perp - self._yp_mean, check_finite=False)
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        xf_q, xp_q, has_q = self._build_both_agg(meta_query)
        xfc = xf_q - self._x_mean
        xpc = xp_q - self._xp_mean
        xfu = (xfc / np.maximum(np.linalg.norm(xfc, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )
        xpu = (xpc / np.maximum(np.linalg.norm(xpc, axis=1, keepdims=True), 1e-8)).astype(
            np.float32
        )

        line_to_i = {ln: idx for idx, ln in enumerate(ALL_LINES)}
        q_lines = meta_query["line"].to_numpy()
        li_q = np.array([line_to_i.get(str(ln), 0) for ln in q_lines], dtype=np.int64)
        kc_q = self._k_cell[np.ix_(li_q, self._li_tr)]

        kf_q = kc_q * self._sharp_kernel(xfu, self._x_tr_unit)
        kp_q = kc_q * self._sharp_kernel(xpu, self._xp_tr_unit)

        c_hat = self._c_mean + kf_q @ self._alpha_c
        p_perp = self._yp_mean + kp_q @ self._alpha
        preds = np.zeros_like(p_perp)
        for ln in ALL_LINES:
            ml = q_lines == ln
            if np.any(ml):
                u = self._u_lm_500[ln]
                p_ml = p_perp[ml] - np.outer(p_perp[ml] @ u, u)
                preds[ml] = p_ml + self.c_scale * np.outer(c_hat[ml], u)

        v = solve_triangular(self._chol, kp_q.T, lower=True, check_finite=False)
        k_self = np.diag(self._k_cell)[li_q]
        self.last_pred_var_ = np.maximum(k_self - np.sum(v * v, axis=0), 1e-6)

        if not np.all(has_q):
            preds[~has_q] = self._yp_mean
            self.last_pred_var_[~has_q] = 1.0
        return preds

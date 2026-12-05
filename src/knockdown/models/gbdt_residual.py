"""Step 6: Latent-Residual LightGBM on Top SVD Residual Modes + Biological Meta-Features."""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd

from knockdown.data import SCORED_LINES
from knockdown.models.base import ALL_LINES, ModelContext, SourceLookup, impute_source_matrix
from knockdown.models.bayesian_gp import soft_row_normalize


class LatentResidualGBDTModel:
    """Step 6: Exact-LOO SVD-Ridge base + LightGBM predicting top-K residual SVD modes.

    Exploits the empirical finding that ~48% of linear residual variance lies in the
    top 10 singular modes (including the ``line_mean_response`` stress axis) and that
    ``baseline_expression`` of ``target_gene`` gates knockdown potency.
    """

    name = "step6_latent_residual_lgbm"

    def __init__(
        self,
        svd_in_dim: int = 128,
        gbdt_feat_svd_dim: int = 48,
        n_resid_modes: int = 24,
        ridge_alpha: float = 1.5,
        tau_src: float = 30.0,
        eps_quantile: float = 0.5,
        n_estimators: int = 160,
        learning_rate: float = 0.04,
        num_leaves: int = 15,
        seed: int = 42,
    ) -> None:
        self.svd_in_dim = svd_in_dim
        self.gbdt_feat_svd_dim = gbdt_feat_svd_dim
        self.n_resid_modes = n_resid_modes
        self.ridge_alpha = ridge_alpha
        self.tau_src = tau_src
        self.eps_quantile = eps_quantile
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.seed = seed

        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._line_rms: dict[str, float] = {}
        self._x_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._vt_in: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._y_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._line_ridge: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._vt_resid: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._boosters: list[lgb.LGBMRegressor] = []
        self._baseline_log: dict[str, np.ndarray] = {}
        self._gene_to_col: dict[str, int] = {}
        self._line_mean_unit: dict[str, np.ndarray] = {}
        self._n_scored: int = 0

    def _build_source_and_meta(
        self, meta_q: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_q = len(meta_q)
        n_feat = self._x_imp.shape[1]
        x_agg = np.zeros((n_q, n_feat), dtype=np.float64)
        has_src = np.zeros(n_q, dtype=bool)

        # Compact tabular meta-features:
        # [4 target_line one-hot, 6 src reliability weights, k_scored, k_extra,
        #  max_ncells_log, mean_ncells_log, agg_rms,
        #  6 src stress dot products, target_gene baseline_expr in target_line,
        #  mean baseline_expr across src lines, ratio target/src baseline_expr]
        meta_feats = np.zeros((n_q, 4 + 6 + 5 + 6 + 3), dtype=np.float64)
        scored_set = set(SCORED_LINES)
        tline_to_i = {ln: i for i, ln in enumerate(SCORED_LINES)}
        aline_to_i = {ln: i for i, ln in enumerate(ALL_LINES)}

        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            g_str = str(g)
            if t_str in tline_to_i:
                meta_feats[i, tline_to_i[t_str]] = 1.0

            num = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            k_sc = 0
            k_ex = 0
            nc_vals: list[float] = []
            src_lines_seen: list[str] = []

            for r_idx, s_line, nc in self._lookup.by_gene.get(g_str, ()):
                if s_line == t_str:
                    continue
                rel = nc / (nc + self.tau_src)
                w_line = 0.85 if s_line not in scored_set else 1.0
                w = w_line * rel
                v_norm = self._x_imp[r_idx] / self._line_rms[s_line]
                num += w * v_norm
                den += w
                if s_line in scored_set:
                    k_sc += 1
                else:
                    k_ex += 1
                nc_vals.append(nc)
                src_lines_seen.append(s_line)
                if s_line in aline_to_i:
                    slot = aline_to_i[s_line]
                    meta_feats[i, 4 + slot] = rel
                    lm_u = self._line_mean_unit.get(s_line)
                    if lm_u is not None:
                        meta_feats[i, 15 + slot] = float(np.dot(v_norm, lm_u))

            if den > 0.0:
                x_agg[i] = num / den
                has_src[i] = True
                meta_feats[i, 10] = float(k_sc)
                meta_feats[i, 11] = float(k_ex)
                meta_feats[i, 12] = float(np.log1p(max(nc_vals)))
                meta_feats[i, 13] = float(np.log1p(np.mean(nc_vals)))
                meta_feats[i, 14] = float(np.sqrt(np.mean(x_agg[i] ** 2)))

            # Baseline expression features of target_gene
            g_col = self._gene_to_col.get(g_str)
            if g_col is not None and t_str in self._baseline_log:
                b_tgt = float(self._baseline_log[t_str][g_col])
                b_srcs = [
                    float(self._baseline_log[sl][g_col])
                    for sl in src_lines_seen
                    if sl in self._baseline_log
                ]
                b_src_mean = float(np.mean(b_srcs)) if b_srcs else b_tgt
                meta_feats[i, 21] = b_tgt
                meta_feats[i, 22] = b_src_mean
                meta_feats[i, 23] = b_tgt / max(b_src_mean, 0.05)

        return x_agg, has_src, meta_feats

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> LatentResidualGBDTModel:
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
        self._gene_to_col = {g: i for i, g in enumerate(context.gene_cols)}

        # Precompute baseline log1p(CP10K) and unit line_mean_response vectors.
        gene_list = list(context.gene_cols)
        b_df = context.baseline_df.set_index("line")[gene_list]
        self._baseline_log = {
            str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
            for ln in b_df.index
        }
        lm_df = context.line_mean_df.set_index("line")[gene_list]
        self._line_mean_unit = {}
        for ln in lm_df.index:
            v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
            self._line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)

        sc_mask = ~meta_tr["extra_line"].to_numpy(dtype=bool)
        meta_sc = meta_tr.loc[sc_mask].reset_index(drop=True)
        y_sc = x_tr[sc_mask][:, context.scored_col_idx].astype(np.float64)
        self._n_scored = y_sc.shape[1]

        x_agg, has_src, meta_feats = self._build_source_and_meta(meta_sc)
        x_use = x_agg[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_sc.loc[has_src].reset_index(drop=True)
        mf_use = meta_feats[has_src]

        y_norm, _ = soft_row_normalize(y_raw, eps_quantile=self.eps_quantile)
        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        self._y_mean = np.mean(y_norm, axis=0, keepdims=True)

        # Truncated SVD on centered training source profiles (strictly inside meta_tr).
        xc = x_use - self._x_mean
        r_in = min(self.svd_in_dim, min(xc.shape) - 1)
        u_in, s_in, vt_in = randomized_svd(xc, n_components=r_in, random_state=self.seed)
        self._vt_in = vt_in
        z_in = u_in * s_in[None, :]  # (n_use, r_in)

        # Fit per-line linear Ridge on z_in and compute exact LOO predictions.
        self._line_ridge = {}
        loo_base = np.zeros_like(y_norm)
        lines_arr = meta_use["line"].to_numpy()
        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float64)

        for line in SCORED_LINES:
            m_l = lines_arr == line
            if np.sum(m_l) < 20:
                continue
            zl = z_in[m_l]
            yl = y_norm[m_l]
            wl = nc_arr[m_l] / (nc_arr[m_l] + self.tau_src)
            sw = np.sqrt(wl)
            zm = np.sum(wl[:, None] * zl, axis=0, keepdims=True) / np.sum(wl)
            ym = np.sum(wl[:, None] * yl, axis=0, keepdims=True) / np.sum(wl)
            zw = sw[:, None] * (zl - zm)
            yw = sw[:, None] * (yl - ym)

            # Scale-normalized Ridge in SVD space
            cov = zw.T @ zw
            lam = self.ridge_alpha * float(np.mean(np.diag(cov)))
            a_inv = np.linalg.inv(cov + lam * np.eye(r_in))
            w_mat = a_inv @ (zw.T @ yw)
            self._line_ridge[line] = (zm, ym, w_mat)

            # Exact LOO predictions
            h_diag = np.sum((zw @ a_inv) * zw, axis=1)
            yw_hat = zw @ w_mat
            loo_yw = yw - (yw - yw_hat) / np.maximum(1.0 - h_diag, 1e-5)[:, None]
            loo_base[m_l] = loo_yw / sw[:, None] + ym

        # Extract top-K SVD modes of exact LOO residuals and fit LightGBM per mode.
        resid_loo = y_norm - loo_base
        k_modes = min(self.n_resid_modes, min(resid_loo.shape) - 1)
        u_r, s_r, vt_r = randomized_svd(resid_loo, n_components=k_modes, random_state=self.seed)
        self._vt_resid = vt_r  # (k_modes, 500)
        z_resid_tgt = u_r * s_r[None, :]  # (n_use, k_modes)

        # Tabular feature matrix for LightGBM: top gbdt_feat_svd_dim SVD dims + 24 bio/meta features
        r_g = min(self.gbdt_feat_svd_dim, r_in)
        x_tab = np.hstack([z_in[:, :r_g], mf_use])
        sample_w = nc_arr / (nc_arr + self.tau_src)

        self._boosters = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k in range(k_modes):
                model = lgb.LGBMRegressor(
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    num_leaves=self.num_leaves,
                    max_depth=4,
                    min_child_samples=25,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.7,
                    reg_alpha=1.0,
                    reg_lambda=5.0,
                    random_state=self.seed + k,
                    n_jobs=4,
                    verbose=-1,
                )
                model.fit(x_tab, z_resid_tgt[:, k], sample_weight=sample_w)
                self._boosters.append(model)

        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_agg, has_src, meta_feats = self._build_source_and_meta(meta_query)
        z_in = (x_agg - self._x_mean) @ self._vt_in.T

        base_preds = np.repeat(self._y_mean, len(meta_query), axis=0)
        lines_q = meta_query["line"].to_numpy()
        for line, (zm, ym, w_mat) in self._line_ridge.items():
            m_l = (lines_q == line) & has_src
            if np.any(m_l):
                base_preds[m_l] = (z_in[m_l] - zm) @ w_mat + ym

        r_g = min(self.gbdt_feat_svd_dim, z_in.shape[1])
        x_tab = np.hstack([z_in[:, :r_g], meta_feats])
        z_resid_pred = np.column_stack([b.predict(x_tab) for b in self._boosters])
        resid_pred = z_resid_pred @ self._vt_resid

        preds = base_preds + resid_pred
        if not np.all(has_src):
            preds[~has_src] = self._y_mean
        return preds

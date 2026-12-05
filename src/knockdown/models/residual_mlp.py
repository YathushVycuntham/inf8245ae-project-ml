"""Step 7: PyTorch Direct-Pearson-Loss Residual MLP Deep Ensemble."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn

from knockdown.data import SCORED_LINES
from knockdown.models.base import ALL_LINES, ModelContext, SourceLookup, impute_source_matrix
from knockdown.models.bayesian_gp import soft_row_normalize


class _FiLMResidualNet(nn.Module):
    """Bottleneck Residual MLP with line-conditioned FiLM modulation and direct skip highway."""

    def __init__(
        self,
        in_dim: int,
        n_scored: int,
        cond_dim: int,
        hidden_dim: int = 384,
        bottleneck_dim: int = 192,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.skip_scale = nn.Linear(cond_dim, n_scored)
        self.skip_bias = nn.Linear(cond_dim, n_scored)
        nn.init.zeros_(self.skip_scale.weight)
        nn.init.ones_(self.skip_scale.bias)
        nn.init.zeros_(self.skip_bias.weight)
        nn.init.zeros_(self.skip_bias.bias)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.film_gamma = nn.Linear(cond_dim, hidden_dim)
        self.film_beta = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.ones_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout * 0.7)
        self.head = nn.Linear(hidden_dim, n_scored)

    def forward(
        self,
        x_in: torch.Tensor,
        x_skip_scored: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(x_in)
        h = self.act(h + self.res_block(h))
        h = h * self.film_gamma(cond) + self.film_beta(cond)
        delta = self.head(self.drop(h))
        return x_skip_scored * self.skip_scale(cond) + self.skip_bias(cond) + delta


def _masked_pearson_mse_loss(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    y_norm: torch.Tensor,
    mask: torch.Tensor,
    sample_w: torch.Tensor,
    mse_weight: float = 0.15,
) -> torch.Tensor:
    """Direct competition surrogate: weighted (1 - masked Pearson) + small soft-norm MSE."""
    cnt = mask.sum(dim=1, keepdim=True).clamp(min=2.0)
    p_m = pred * mask
    y_m = y_true * mask
    p_mean = p_m.sum(dim=1, keepdim=True) / cnt
    y_mean = y_m.sum(dim=1, keepdim=True) / cnt
    p_c = (pred - p_mean) * mask
    y_c = (y_true - y_mean) * mask
    num = (p_c * y_c).sum(dim=1)
    p_ss = (p_c * p_c).sum(dim=1).clamp(min=1e-8)
    y_ss = (y_c * y_c).sum(dim=1).clamp(min=1e-8)
    den = torch.sqrt(p_ss * y_ss)
    pearson_loss = 1.0 - num / den

    mse_row = (((pred - y_norm) ** 2) * mask).sum(dim=1) / cnt.squeeze(1)
    total = pearson_loss + mse_weight * mse_row
    return (total * sample_w).sum() / sample_w.sum().clamp(min=1e-8)


class PearsonResidualMLPModel:
    """Step 7: 5-Seed PyTorch Deep Ensemble trained with Direct Masked Pearson Loss.

    Uses SVD-compressed 6,546-gene source profiles + direct 500-gene skip highway +
    cell-line/baseline FiLM conditioning. Stores epistemic ensemble disagreement in
    ``last_pred_var_`` for downstream Bayesian stacking.
    """

    name = "step7_pearson_mlp_ensemble"

    def __init__(
        self,
        svd_dim: int = 256,
        hidden_dim: int = 384,
        bottleneck_dim: int = 192,
        dropout: float = 0.35,
        n_seeds: int = 5,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 2e-2,
        tau_src: float = 30.0,
        eps_quantile: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.svd_dim = svd_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.dropout = dropout
        self.n_seeds = n_seeds
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.tau_src = tau_src
        self.eps_quantile = eps_quantile
        self.seed = seed

        self.last_pred_var_: np.ndarray = np.zeros(0, dtype=np.float64)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._scored_col_idx: np.ndarray = np.zeros(0, dtype=np.int64)
        self._line_rms: dict[str, float] = {}
        self._x_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._vt_in: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._z_std: np.ndarray = np.ones((1, 1), dtype=np.float64)
        self._skip_std: np.ndarray = np.ones((1, 1), dtype=np.float64)
        self._baseline_log: dict[str, np.ndarray] = {}
        self._gene_to_col: dict[str, int] = {}
        self._line_mean_unit: dict[str, np.ndarray] = {}
        self._models: list[_FiLMResidualNet] = []
        self._n_scored: int = 0

    def _build_features(
        self, meta_q: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_q = len(meta_q)
        n_feat = self._x_imp.shape[1]
        x_agg = np.zeros((n_q, n_feat), dtype=np.float64)
        has_src = np.zeros(n_q, dtype=bool)
        # Conditioning: 4 target-line one-hot + 6 src reliabilities + 6 stress projs + 3 baseline
        cond = np.zeros((n_q, 4 + 6 + 6 + 3), dtype=np.float64)

        scored_set = set(SCORED_LINES)
        tline_to_i = {ln: i for i, ln in enumerate(SCORED_LINES)}
        aline_to_i = {ln: i for i, ln in enumerate(ALL_LINES)}

        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            g_str = str(g)
            if t_str in tline_to_i:
                cond[i, tline_to_i[t_str]] = 1.0

            num = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            src_lines_seen: list[str] = []
            for r_idx, s_line, nc in self._lookup.by_gene.get(g_str, ()):
                if s_line == t_str:
                    continue
                rel = nc / (nc + self.tau_src)
                w = (0.85 if s_line not in scored_set else 1.0) * rel
                v_norm = self._x_imp[r_idx] / self._line_rms[s_line]
                num += w * v_norm
                den += w
                src_lines_seen.append(s_line)
                if s_line in aline_to_i:
                    slot = aline_to_i[s_line]
                    cond[i, 4 + slot] = rel
                    lm_u = self._line_mean_unit.get(s_line)
                    if lm_u is not None:
                        cond[i, 10 + slot] = float(np.dot(v_norm, lm_u)) / 10.0

            if den > 0.0:
                x_agg[i] = num / den
                has_src[i] = True

            g_col = self._gene_to_col.get(g_str)
            if g_col is not None and t_str in self._baseline_log:
                b_tgt = float(self._baseline_log[t_str][g_col])
                b_srcs = [
                    float(self._baseline_log[sl][g_col])
                    for sl in src_lines_seen
                    if sl in self._baseline_log
                ]
                b_src_mean = float(np.mean(b_srcs)) if b_srcs else b_tgt
                cond[i, 16] = b_tgt / 5.0
                cond[i, 17] = b_src_mean / 5.0
                cond[i, 18] = np.clip(b_tgt / max(b_src_mean, 0.05), 0.0, 3.0) / 3.0

        x_skip = x_agg[:, self._scored_col_idx]
        return x_agg, x_skip, cond, has_src

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> PearsonResidualMLPModel:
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
        self._scored_col_idx = context.scored_col_idx
        self._n_scored = len(context.scored_genes)
        self._line_rms = {
            line: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for line, rows in lookup.line_rows.items()
            if rows
        }
        self._gene_to_col = {g: i for i, g in enumerate(context.gene_cols)}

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

        x_agg, x_skip, cond, has_src = self._build_features(meta_sc)
        x_use = x_agg[has_src]
        skip_use = x_skip[has_src]
        cond_use = cond[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_sc.loc[has_src].reset_index(drop=True)

        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        xc = x_use - self._x_mean
        r_in = min(self.svd_dim, min(xc.shape) - 1)
        u_in, s_in, vt_in = randomized_svd(xc, n_components=r_in, random_state=self.seed)
        self._vt_in = vt_in
        z_in = u_in * s_in[None, :]
        self._z_std = np.maximum(np.std(z_in, axis=0, keepdims=True), 1e-6)
        z_std = z_in / self._z_std

        self._skip_std = np.maximum(np.std(skip_use, axis=0, keepdims=True), 1e-6)
        skip_std = skip_use / self._skip_std

        parts = [z_std, skip_std, cond_use]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_use))
        x_in_full = np.hstack(parts).astype(np.float32)
        skip_f32 = skip_std.astype(np.float32)
        cond_f32 = cond_use.astype(np.float32)

        y_norm, _ = soft_row_normalize(y_raw, eps_quantile=self.eps_quantile)
        gene_to_idx = {g: i for i, g in enumerate(context.scored_genes)}
        mask_arr = (~np.isnan(y_raw)).astype(np.float32)
        for r_idx, tg in enumerate(meta_use["target_gene"]):
            s_idx = gene_to_idx.get(str(tg))
            if s_idx is not None:
                mask_arr[r_idx, s_idx] = 0.0
        y_true_f32 = np.nan_to_num(y_raw, nan=0.0).astype(np.float32)
        y_norm_f32 = y_norm.astype(np.float32)
        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        sample_w_f32 = nc / (nc + float(self.tau_src))

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_skip = torch.from_numpy(skip_f32).to(self._device)
        t_cond = torch.from_numpy(cond_f32).to(self._device)
        t_yt = torch.from_numpy(y_true_f32).to(self._device)
        t_yn = torch.from_numpy(y_norm_f32).to(self._device)
        t_mask = torch.from_numpy(mask_arr).to(self._device)
        t_w = torch.from_numpy(sample_w_f32).to(self._device)

        n_rows = len(x_in_full)
        self._models = []

        for s_idx in range(self.n_seeds):
            torch.manual_seed(self.seed + s_idx * 101)
            net = _FiLMResidualNet(
                in_dim=x_in_full.shape[1],
                n_scored=self._n_scored,
                cond_dim=cond_f32.shape[1],
                hidden_dim=self.hidden_dim,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.dropout,
            ).to(self._device)
            opt = torch.optim.AdamW(
                net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            rng = np.random.default_rng(self.seed + s_idx * 101)

            net.train()
            for _ in range(self.epochs):
                perm = rng.permutation(n_rows)
                for start in range(0, n_rows, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    opt.zero_grad(set_to_none=True)
                    out = net(t_x[idx], t_skip[idx], t_cond[idx])
                    loss = _masked_pearson_mse_loss(
                        out, t_yt[idx], t_yn[idx], t_mask[idx], t_w[idx]
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            net.eval()
            self._models.append(net)

        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_agg, x_skip, cond, _ = self._build_features(meta_query)
        z_std = ((x_agg - self._x_mean) @ self._vt_in.T) / self._z_std
        skip_std = x_skip / self._skip_std
        parts = [z_std, skip_std, cond]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_query))
        x_in_full = np.hstack(parts).astype(np.float32)

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_skip = torch.from_numpy(skip_std.astype(np.float32)).to(self._device)
        t_cond = torch.from_numpy(cond.astype(np.float32)).to(self._device)

        seed_preds = []
        with torch.no_grad():
            for net in self._models:
                out = net(t_x, t_skip, t_cond).cpu().numpy().astype(np.float64)
                # Row z-score each ensemble member before averaging so Pearson aligns cleanly.
                c = out - out.mean(axis=1, keepdims=True)
                std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
                seed_preds.append(c / np.maximum(std, 1e-8))

        stack = np.stack(seed_preds, axis=0)  # (S, N, 500)
        self.last_pred_var_ = np.mean(np.var(stack, axis=0), axis=1)
        return np.mean(stack, axis=0)


class SixLinePearsonMLPModel:
    """Step 9: 6-Line Direct-Pearson SVD-384 FiLM Residual MLP Deep Ensemble.

    Trains on ALL 6 cell lines (~8,000 perturbations) with ``extra_line_weight = 0.35``
    inverse-variance weighting (matching Step 8's noisy X-Atlas target framing) and
    SVD-384 compression to avoid high-dimensional overfitting while keeping exact
    masked Pearson loss + 5-seed Deep Ensemble epistemic variance.
    """

    name = "step9_sixline_pearson_mlp"

    def __init__(
        self,
        svd_dim: int = 384,
        hidden_dim: int = 448,
        bottleneck_dim: int = 224,
        dropout: float = 0.35,
        n_seeds: int = 5,
        epochs: int = 55,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 2.5e-2,
        tau_src: float = 30.0,
        extra_line_weight: float = 0.35,
        eps_quantile: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.svd_dim = svd_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.dropout = dropout
        self.n_seeds = n_seeds
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.tau_src = tau_src
        self.extra_line_weight = extra_line_weight
        self.eps_quantile = eps_quantile
        self.seed = seed

        self.last_pred_var_: np.ndarray = np.zeros(0, dtype=np.float64)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lookup: SourceLookup | None = None
        self._x_imp: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._scored_col_idx: np.ndarray = np.zeros(0, dtype=np.int64)
        self._line_rms: dict[str, float] = {}
        self._x_mean: np.ndarray = np.zeros((1, 0), dtype=np.float64)
        self._vt_in: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self._z_std: np.ndarray = np.ones((1, 1), dtype=np.float64)
        self._skip_std: np.ndarray = np.ones((1, 1), dtype=np.float64)
        self._baseline_log: dict[str, np.ndarray] = {}
        self._gene_to_col: dict[str, int] = {}
        self._line_mean_unit: dict[str, np.ndarray] = {}
        self._models: list[_FiLMResidualNet] = []
        self._n_scored: int = 0

    def _build_features(
        self, meta_q: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._lookup is not None
        n_q = len(meta_q)
        n_feat = self._x_imp.shape[1]
        x_agg = np.zeros((n_q, n_feat), dtype=np.float64)
        has_src = np.zeros(n_q, dtype=bool)
        # Conditioning: 6 target-line one-hots + 6 src rel + 6 stress projs + 3 baseline = 21
        cond = np.zeros((n_q, 6 + 6 + 6 + 3), dtype=np.float64)

        scored_set = set(SCORED_LINES)
        aline_to_i = {ln: i for i, ln in enumerate(ALL_LINES)}

        for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
            t_str = str(t_line)
            g_str = str(g)
            if t_str in aline_to_i:
                cond[i, aline_to_i[t_str]] = 1.0

            num = np.zeros(n_feat, dtype=np.float64)
            den = 0.0
            src_lines_seen: list[str] = []
            for r_idx, s_line, nc in self._lookup.by_gene.get(g_str, ()):
                if s_line == t_str:
                    continue
                rel = nc / (nc + self.tau_src)
                w = (0.85 if s_line not in scored_set else 1.0) * rel
                v_norm = self._x_imp[r_idx] / self._line_rms[s_line]
                num += w * v_norm
                den += w
                src_lines_seen.append(s_line)
                if s_line in aline_to_i:
                    slot = aline_to_i[s_line]
                    cond[i, 6 + slot] = rel
                    lm_u = self._line_mean_unit.get(s_line)
                    if lm_u is not None:
                        cond[i, 12 + slot] = float(np.dot(v_norm, lm_u)) / 10.0

            if den > 0.0:
                x_agg[i] = num / den
                has_src[i] = True

            g_col = self._gene_to_col.get(g_str)
            if g_col is not None and t_str in self._baseline_log:
                b_tgt = float(self._baseline_log[t_str][g_col])
                b_srcs = [
                    float(self._baseline_log[sl][g_col])
                    for sl in src_lines_seen
                    if sl in self._baseline_log
                ]
                b_src_mean = float(np.mean(b_srcs)) if b_srcs else b_tgt
                cond[i, 18] = b_tgt / 5.0
                cond[i, 19] = b_src_mean / 5.0
                cond[i, 20] = np.clip(b_tgt / max(b_src_mean, 0.05), 0.0, 3.0) / 3.0

        x_skip = x_agg[:, self._scored_col_idx]
        return x_agg, x_skip, cond, has_src

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> SixLinePearsonMLPModel:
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
        self._scored_col_idx = context.scored_col_idx
        self._n_scored = len(context.scored_genes)
        self._line_rms = {
            line: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for line, rows in lookup.line_rows.items()
            if rows
        }
        self._gene_to_col = {g: i for i, g in enumerate(context.gene_cols)}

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

        # Train on ALL 6 lines (where >=1 source line is available).
        if self.use_tg_prior:
            self._fit_tg_emb(lookup)

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        x_agg, x_skip, cond, has_src = self._build_features(meta_tr)
        x_use = x_agg[has_src]
        skip_use = x_skip[has_src]
        cond_use = cond[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_tr.loc[has_src].reset_index(drop=True)

        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        xc = x_use - self._x_mean
        r_in = min(self.svd_dim, min(xc.shape) - 1)
        u_in, s_in, vt_in = randomized_svd(xc, n_components=r_in, random_state=self.seed)
        self._vt_in = vt_in
        z_in = u_in * s_in[None, :]
        self._z_std = np.maximum(np.std(z_in, axis=0, keepdims=True), 1e-6)
        z_std = z_in / self._z_std

        self._skip_std = np.maximum(np.std(skip_use, axis=0, keepdims=True), 1e-6)
        skip_std = skip_use / self._skip_std

        parts = [z_std, skip_std, cond_use]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_use))
        x_in_full = np.hstack(parts).astype(np.float32)
        skip_f32 = skip_std.astype(np.float32)
        cond_f32 = cond_use.astype(np.float32)

        # Normalize Y per line so all 6 lines sit on matched scale for MSE stabilizer.
        y_norm = np.zeros_like(y_raw)
        lines_use = meta_use["line"].to_numpy()
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml], _ = soft_row_normalize(y_raw[ml], eps_quantile=self.eps_quantile)

        gene_to_idx = {g: i for i, g in enumerate(context.scored_genes)}
        mask_arr = (~np.isnan(y_raw)).astype(np.float32)
        for r_idx, tg in enumerate(meta_use["target_gene"]):
            s_idx = gene_to_idx.get(str(tg))
            if s_idx is not None:
                mask_arr[r_idx, s_idx] = 0.0
        y_true_f32 = np.nan_to_num(y_raw, nan=0.0).astype(np.float32)
        y_norm_f32 = y_norm.astype(np.float32)

        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        is_extra = meta_use["extra_line"].to_numpy(dtype=bool)
        rel_w = nc / (nc + float(self.tau_src))
        sample_w_f32 = np.where(is_extra, float(self.extra_line_weight) * rel_w, rel_w)

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_skip = torch.from_numpy(skip_f32).to(self._device)
        t_cond = torch.from_numpy(cond_f32).to(self._device)
        t_yt = torch.from_numpy(y_true_f32).to(self._device)
        t_yn = torch.from_numpy(y_norm_f32).to(self._device)
        t_mask = torch.from_numpy(mask_arr).to(self._device)
        t_w = torch.from_numpy(sample_w_f32).to(self._device)

        n_rows = len(x_in_full)
        self._models = []

        for s_idx in range(self.n_seeds):
            torch.manual_seed(self.seed + s_idx * 101)
            net = _FiLMResidualNet(
                in_dim=x_in_full.shape[1],
                n_scored=self._n_scored,
                cond_dim=cond_f32.shape[1],
                hidden_dim=self.hidden_dim,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.dropout,
            ).to(self._device)
            opt = torch.optim.AdamW(
                net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            rng = np.random.default_rng(self.seed + s_idx * 101)

            net.train()
            for _ in range(self.epochs):
                perm = rng.permutation(n_rows)
                for start in range(0, n_rows, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    opt.zero_grad(set_to_none=True)
                    out = net(t_x[idx], t_skip[idx], t_cond[idx])
                    loss = _masked_pearson_mse_loss(
                        out, t_yt[idx], t_yn[idx], t_mask[idx], t_w[idx], mse_weight=0.10
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            net.eval()
            self._models.append(net)

        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_agg, x_skip, cond, _ = self._build_features(meta_query)
        z_std = ((x_agg - self._x_mean) @ self._vt_in.T) / self._z_std
        skip_std = x_skip / self._skip_std
        parts = [z_std, skip_std, cond]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_query))
        x_in_full = np.hstack(parts).astype(np.float32)

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_skip = torch.from_numpy(skip_std.astype(np.float32)).to(self._device)
        t_cond = torch.from_numpy(cond.astype(np.float32)).to(self._device)

        seed_preds = []
        with torch.no_grad():
            for net in self._models:
                out = net(t_x, t_skip, t_cond).cpu().numpy().astype(np.float64)
                c = out - out.mean(axis=1, keepdims=True)
                std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
                seed_preds.append(c / np.maximum(std, 1e-8))

        stack = np.stack(seed_preds, axis=0)
        self.last_pred_var_ = np.mean(np.var(stack, axis=0), axis=1)
        return np.mean(stack, axis=0)


class _PureAuxResNet(nn.Module):
    """Empirically tuned shallow-wide bottleneck ResNet with skip=none and aux SVD head."""

    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
        in_dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout) if in_dropout > 0 else nn.Identity()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fg = nn.Linear(cond_dim, hidden_dim)
        self.fb = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.fg.weight)
        nn.init.ones_(self.fg.bias)
        nn.init.zeros_(self.fb.weight)
        nn.init.zeros_(self.fb.bias)
        self.act = nn.SiLU()
        self.head_drop = nn.Dropout(dropout * 0.7)
        self.head = nn.Linear(hidden_dim, n_scored)
        self.aux_head = nn.Linear(hidden_dim, aux_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.act(h + self.res_block(h))
        h = h * self.fg(cond) + self.fb(cond)
        hd = self.head_drop(h)
        return self.head(hd), self.aux_head(hd)


class PureAuxResNetModel(SixLinePearsonMLPModel):
    """Step 11: Verified PureResNet (skip=none, SVD-160+sk500, in_drop=0.45, aux_256, Mixup)."""

    name = "step11_pure_aux_resnet"

    def __init__(
        self,
        svd_dim: int = 160,
        aux_dim: int = 256,
        aux_weight: float = 0.20,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
        in_dropout: float = 0.45,
        noise_std: float = 0.10,
        mixup_p: float = 0.40,
        n_seeds: int = 8,
        epochs: int = 95,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 7e-2,
        tau_src: float = 30.0,
        extra_line_weight: float = 0.35,
        eps_quantile: float = 0.5,
        use_tg_prior: bool = False,
        tg_rank: int = 64,
        seed: int = 42,
    ) -> None:
        super().__init__(
            svd_dim=svd_dim,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            dropout=dropout,
            n_seeds=n_seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            tau_src=tau_src,
            extra_line_weight=extra_line_weight,
            eps_quantile=eps_quantile,
            seed=seed,
        )
        self.aux_dim = aux_dim
        self.aux_weight = aux_weight
        self.in_dropout = in_dropout
        self.noise_std = noise_std
        self.mixup_p = mixup_p
        self.use_tg_prior = use_tg_prior
        self.tg_rank = tg_rank
        self._tg_emb: dict[str, np.ndarray] = {}
        self._tg_dim: int = tg_rank + len(ALL_LINES) + 1

    def _fit_tg_emb(self, lookup: SourceLookup) -> None:
        x_norm = np.zeros_like(self._x_imp)
        for line, rows in lookup.line_rows.items():
            if rows:
                x_norm[rows], _ = soft_row_normalize(
                    self._x_imp[rows], eps_quantile=self.eps_quantile
                )
        _, s, vt = randomized_svd(
            x_norm - x_norm.mean(axis=0, keepdims=True),
            n_components=self.tg_rank,
            random_state=self.seed,
        )
        v_gene = vt.T * np.sqrt(np.maximum(s, 1e-8))[None, :]
        v_gene = v_gene / np.maximum(np.linalg.norm(v_gene, axis=1, keepdims=True), 1e-8)
        v_gene = (v_gene - v_gene.mean(axis=0, keepdims=True)) / np.maximum(
            v_gene.std(axis=0, keepdims=True), 1e-6
        )

        b_mat = np.column_stack([self._baseline_log[ln] for ln in ALL_LINES])
        b_mat = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(
            b_mat.std(axis=0, keepdims=True), 1e-6
        )

        self._tg_emb = {
            g: np.concatenate([v_gene[col_idx], b_mat[col_idx], [1.0]])
            for g, col_idx in self._gene_to_col.items()
        }

    def _build_tg_mat(self, meta_q: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(meta_q), self._tg_dim), dtype=np.float64)
        for i, g in enumerate(meta_q["target_gene"]):
            v = self._tg_emb.get(str(g))
            if v is not None:
                out[i] = v
        return out

    def fit(
        self,
        meta_tr: pd.DataFrame,
        x_tr: np.ndarray,
        context: ModelContext,
    ) -> PureAuxResNetModel:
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
        self._scored_col_idx = context.scored_col_idx
        self._n_scored = len(context.scored_genes)
        self._line_rms = {
            line: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for line, rows in lookup.line_rows.items()
            if rows
        }
        self._gene_to_col = {g: i for i, g in enumerate(context.gene_cols)}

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

        if self.use_tg_prior:
            self._fit_tg_emb(lookup)

        y_sc = x_tr[:, context.scored_col_idx].astype(np.float64)
        x_agg, x_skip, cond, has_src = self._build_features(meta_tr)
        x_use = x_agg[has_src]
        skip_use = x_skip[has_src]
        cond_use = cond[has_src]
        y_raw = y_sc[has_src]
        meta_use = meta_tr.loc[has_src].reset_index(drop=True)

        self._x_mean = np.mean(x_use, axis=0, keepdims=True)
        xc = x_use - self._x_mean
        r_in = min(self.svd_dim, min(xc.shape) - 1)
        u_in, s_in, vt_in = randomized_svd(xc, n_components=r_in, random_state=self.seed)
        self._vt_in = vt_in
        z_in = u_in * s_in[None, :]
        self._z_std = np.maximum(np.std(z_in, axis=0, keepdims=True), 1e-6)
        z_std = z_in / self._z_std

        self._skip_std = np.maximum(np.std(skip_use, axis=0, keepdims=True), 1e-6)
        skip_std = skip_use / self._skip_std

        parts = [z_std, skip_std, cond_use]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_use))
        x_in_full = np.hstack(parts).astype(np.float32)
        cond_f32 = cond_use.astype(np.float32)

        # Target auxiliary SVD across all 6,546 measured genes (line-normalized).
        y_all_tr = x_imp[has_src]
        y_all_norm = np.zeros_like(y_all_tr)
        lines_use = meta_use["line"].to_numpy()
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_all_norm[ml], _ = soft_row_normalize(y_all_tr[ml], eps_quantile=self.eps_quantile)
        r_aux = min(self.aux_dim, min(y_all_norm.shape) - 1)
        u_y, s_y, _ = randomized_svd(
            y_all_norm - y_all_norm.mean(axis=0, keepdims=True),
            n_components=r_aux,
            random_state=self.seed,
        )
        z_y = (u_y * s_y[None, :]).astype(np.float32)
        z_y = z_y / np.maximum(np.std(z_y, axis=0, keepdims=True), 1e-6)

        y_norm = np.zeros_like(y_raw)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml], _ = soft_row_normalize(y_raw[ml], eps_quantile=self.eps_quantile)

        gene_to_idx = {g: i for i, g in enumerate(context.scored_genes)}
        mask_arr = (~np.isnan(y_raw)).astype(np.float32)
        for r_idx, tg in enumerate(meta_use["target_gene"]):
            s_idx = gene_to_idx.get(str(tg))
            if s_idx is not None:
                mask_arr[r_idx, s_idx] = 0.0
        y_true_f32 = np.nan_to_num(y_raw, nan=0.0).astype(np.float32)
        y_norm_f32 = y_norm.astype(np.float32)

        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        is_extra = meta_use["extra_line"].to_numpy(dtype=bool)
        rel_w = nc / (nc + float(self.tau_src))
        sample_w_f32 = np.where(is_extra, float(self.extra_line_weight) * rel_w, rel_w)

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_cond = torch.from_numpy(cond_f32).to(self._device)
        t_yt = torch.from_numpy(y_true_f32).to(self._device)
        t_yn = torch.from_numpy(y_norm_f32).to(self._device)
        t_mask = torch.from_numpy(mask_arr).to(self._device)
        t_w = torch.from_numpy(sample_w_f32).to(self._device)
        t_yaux = torch.from_numpy(z_y).to(self._device)

        n_rows = len(x_in_full)
        self._models = []
        for s_idx in range(self.n_seeds):
            torch.manual_seed(self.seed + s_idx * 101)
            net = _PureAuxResNet(
                in_dim=x_in_full.shape[1],
                cond_dim=cond_f32.shape[1],
                n_scored=self._n_scored,
                aux_dim=r_aux,
                hidden_dim=self.hidden_dim,
                bottleneck_dim=self.bottleneck_dim,
                dropout=self.dropout,
                in_dropout=self.in_dropout,
            ).to(self._device)
            opt = torch.optim.AdamW(
                net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
            rng = np.random.default_rng(self.seed + s_idx * 101)

            net.train()
            for _ in range(self.epochs):
                perm = rng.permutation(n_rows)
                for start in range(0, n_rows, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    xb, cdb, ytb, ynb = t_x[idx], t_cond[idx], t_yt[idx], t_yn[idx]
                    mb, wb, yab = t_mask[idx], t_w[idx], t_yaux[idx]
                    if self.noise_std > 0.0:
                        xb = xb + self.noise_std * torch.randn_like(xb)
                    if self.mixup_p > 0.0 and rng.random() < self.mixup_p:
                        j_idx = rng.permutation(len(idx))
                        lam = float(rng.beta(0.4, 0.4))
                        xb = lam * xb + (1.0 - lam) * xb[j_idx]
                        cdb = lam * cdb + (1.0 - lam) * cdb[j_idx]
                        ytb = lam * ytb + (1.0 - lam) * ytb[j_idx]
                        ynb = lam * ynb + (1.0 - lam) * ynb[j_idx]
                        mb = mb * mb[j_idx]
                        wb = lam * wb + (1.0 - lam) * wb[j_idx]
                        yab = lam * yab + (1.0 - lam) * yab[j_idx]
                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net(xb, cdb)
                    loss = _masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                    ) + self.aux_weight * torch.mean((out_aux - yab) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            net.eval()
            self._models.append(net)
        return self

    def predict(self, meta_query: pd.DataFrame) -> np.ndarray:
        if self._lookup is None:
            raise RuntimeError("Model must be fit before calling predict().")

        x_agg, x_skip, cond, _ = self._build_features(meta_query)
        z_std = ((x_agg - self._x_mean) @ self._vt_in.T) / self._z_std
        skip_std = x_skip / self._skip_std
        parts = [z_std, skip_std, cond]
        if self.use_tg_prior:
            parts.append(self._build_tg_mat(meta_query))
        x_in_full = np.hstack(parts).astype(np.float32)

        t_x = torch.from_numpy(x_in_full).to(self._device)
        t_cond = torch.from_numpy(cond.astype(np.float32)).to(self._device)

        seed_preds = []
        with torch.no_grad():
            for net in self._models:
                out = net(t_x, t_cond)[0].cpu().numpy().astype(np.float64)
                c = out - out.mean(axis=1, keepdims=True)
                std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
                seed_preds.append(c / np.maximum(std, 1e-8))

        stack = np.stack(seed_preds, axis=0)
        self.last_pred_var_ = np.mean(np.var(stack, axis=0), axis=1)
        return np.mean(stack, axis=0)

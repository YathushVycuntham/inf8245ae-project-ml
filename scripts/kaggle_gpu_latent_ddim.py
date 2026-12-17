"""Kaggle / Colab GPU Trainer — Step 34: LatentDDIM_PathwayDiffusion (Latent-Space Cosine DDIM + MC Posterior Mean).

Unlike gene-space deterministic ODE bridges (Steps 22 & 32) and feedforward Transformers (Step 33),
this model runs stochastic Cosine-schedule Denoising Diffusion (DDIM, eta=0.5) directly inside an
in-fold 192-d biological SVD pathway latent space + explicit 1D u_lm axis:
  - Learns clean x0-prediction in pathway space conditioned on 6-line Cross-Attention,
    exact-LOO Pairwise Ridge latent projection, compressed Raw-6546 context, and tg_prior_71.
  - Supervised jointly on reconstructed 500-gene masked Pearson loss + latent pathway MSE.
  - At inference, draws K=8 stochastic DDIM reverse trajectories per query (Monte Carlo
    posterior expectation E[y | x]) + Jackknife Leave-One-Source-Out TTA + SWA.

Strictly competition data only, exact ``cross_line_10fold`` parity, ``by_gene_full`` test lookup,
and exact WLS ``n_cells / (n_cells + 30)`` weights.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn

SCORED_LINES: tuple[str, ...] = ("K562", "RPE1", "Jurkat", "HepG2")
EXTRA_LINES: tuple[str, ...] = ("HCT116", "HEK293T")
ALL_LINES: tuple[str, ...] = (*SCORED_LINES, *EXTRA_LINES)
META_COLS: tuple[str, ...] = (
    "id",
    "line",
    "target_gene",
    "target_symbol",
    "n_cells",
    "fold",
    "extra_line",
)


def find_data_dir() -> Path:
    for root in (Path("/kaggle/input"), Path("data/raw"), Path("/content/data")):
        if root.exists():
            for path in root.rglob("test.csv"):
                return path.parent
    raise FileNotFoundError("Could not locate test.csv.")


def make_cross_line_folds(meta_df: pd.DataFrame, n_splits: int = 10, seed: int = 42) -> np.ndarray:
    folds = np.full(len(meta_df), -1, dtype=np.int64)
    scored_meta = meta_df.loc[~meta_df["extra_line"].to_numpy(dtype=bool)]
    line_to_idx = {line: i for i, line in enumerate(SCORED_LINES)}
    counts = np.zeros((n_splits, len(SCORED_LINES)), dtype=np.int64)
    totals = np.zeros(n_splits, dtype=np.int64)

    multi_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for gene, grp in scored_meta.groupby("target_gene", sort=True):
        if len(grp) < 2:
            continue
        items = [(int(idx), line_to_idx[str(line)]) for idx, line in zip(grp.index, grp["line"])]
        multi_genes.append((len(items), str(gene), items))

    rng = np.random.default_rng(seed)
    multi_genes.sort(key=lambda x: (-x[0], x[1]))
    ordered_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for m_val in sorted({g[0] for g in multi_genes}, reverse=True):
        bucket = [g for g in multi_genes if g[0] == m_val]
        perm = rng.permutation(len(bucket))
        ordered_genes.extend(bucket[i] for i in perm)

    for _, _, items in ordered_genes:
        used_folds: set[int] = set()
        for pos in rng.permutation(len(items)):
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


def score_pearson(
    y_true: np.ndarray, y_pred: np.ndarray, target_genes: list[str], scored_genes: list[str]
) -> tuple[float, np.ndarray]:
    g2i = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        mask = ~np.isnan(y_true[i])
        si = g2i.get(target_genes[i])
        if si is not None:
            mask[si] = False
        yt, yp = y_true[i, mask], y_pred[i, mask]
        if yt.size < 2:
            scores[i] = 0.0
            continue
        yt_c, yp_c = yt - yt.mean(), yp - yp.mean()
        den = np.sqrt(np.dot(yt_c, yt_c) * np.dot(yp_c, yp_c))
        scores[i] = float(np.dot(yt_c, yp_c) / den) if den > 1e-12 else 0.0
    return float(np.mean(scores)), scores


def row_zscore_np(mat: np.ndarray) -> np.ndarray:
    c = mat - np.mean(mat, axis=1, keepdims=True)
    return c / np.maximum(np.std(c, axis=1, keepdims=True), 1e-8)


def row_zscore_torch(x: torch.Tensor) -> torch.Tensor:
    c = x - x.mean(dim=1, keepdim=True)
    return c / c.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-8).sqrt()


def soft_row_norm(mat: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    valid = ~np.isnan(mat)
    cnt = np.maximum(np.sum(valid, axis=1, keepdims=True), 1)
    means = np.nansum(mat, axis=1, keepdims=True) / cnt
    c = np.where(valid, mat - means, 0.0)
    stds = np.sqrt(np.sum(c * c, axis=1, keepdims=True) / cnt)
    med = float(np.median(stds[stds > 1e-8])) if np.any(stds > 1e-8) else 1.0
    return c / (np.maximum(stds, 1e-6) + alpha * med)


def masked_pearson_loss(
    pred: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    eps = 1e-6
    m_sum = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    p_m = (pred * mask).sum(dim=1, keepdim=True) / m_sum
    t_m = (y_true * mask).sum(dim=1, keepdim=True) / m_sum
    pc = (pred - p_m) * mask
    tc = (y_true - t_m) * mask
    r = (pc * tc).sum(dim=1) / torch.sqrt(
        (pc * pc).sum(dim=1).clamp(min=eps) * (tc * tc).sum(dim=1).clamp(min=eps)
    )
    return ((1.0 - r) * weights).sum() / weights.sum().clamp(min=eps)


def fast_masked_pearson_mean_np(
    yt_mask: np.ndarray, yt_c: np.ndarray, yt_norm: np.ndarray, yt_cnt: np.ndarray, y_pred: np.ndarray
) -> float:
    yp = np.where(yt_mask, y_pred, 0.0)
    yp_m = np.sum(yp, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yp_c = np.where(yt_mask, yp - yp_m, 0.0)
    yp_norm = np.sqrt(np.sum(yp_c * yp_c, axis=1))
    den = yt_norm * yp_norm
    valid = (yt_cnt >= 2.0) & (den > 1e-12)
    r = np.zeros(len(yt_cnt), dtype=np.float64)
    r[valid] = np.sum(yt_c[valid] * yp_c[valid], axis=1) / den[valid]
    return float(np.mean(r))


def solve_dual_ridge_with_loo(
    x_src: np.ndarray,
    y_tgt: np.ndarray,
    weights: np.ndarray,
    alpha_grid: tuple[float, ...],
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sqrt_w = np.sqrt(np.maximum(weights, 1e-8))
    w_sum = float(np.sum(weights))
    x_mean = np.sum(weights[:, None] * x_src, axis=0) / w_sum
    x_c = x_src - x_mean[None, :]
    nan_y = np.isnan(y_tgt)
    y_col_den = np.maximum(np.sum(np.where(nan_y, 0.0, weights[:, None]), axis=0), 1e-8)
    y_mean = np.sum(np.where(nan_y, 0.0, weights[:, None] * y_tgt), axis=0) / y_col_den
    y_c = np.where(nan_y, y_mean[None, :], y_tgt) - y_mean[None, :]
    xw = sqrt_w[:, None] * x_c
    yw = sqrt_w[:, None] * y_c
    evals, evecs = np.linalg.eigh(xw @ xw.T)
    evals = np.maximum(evals, 0.0)
    qt_yw = evecs.T @ yw

    g2i = {g: i for i, g in enumerate(scored_genes)}
    yt_mask = ~nan_y
    for r_idx, tg in enumerate(target_genes):
        si = g2i.get(tg)
        if si is not None:
            yt_mask[r_idx, si] = False
    yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
    yt_zero = np.where(yt_mask, y_tgt, 0.0)
    yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
    yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

    best_alpha, best_pearson = alpha_grid[0], -np.inf
    best_loo, best_dual_w = np.zeros_like(y_tgt), np.zeros_like(yw)
    for alpha in alpha_grid:
        inv_eig = 1.0 / (evals + alpha)
        shrink = evals * inv_eig
        h_diag = np.sum((evecs**2) * shrink[None, :], axis=1)
        h_den = np.maximum(1.0 - h_diag, 1e-6)
        dual_w = evecs @ (inv_eig[:, None] * qt_yw)
        yw_hat = evecs @ (shrink[:, None] * qt_yw)
        loo_y = (yw - (yw - yw_hat) / h_den[:, None]) / sqrt_w[:, None] + y_mean[None, :]
        sc = fast_masked_pearson_mean_np(yt_mask, yt_c, yt_norm, yt_cnt, loo_y)
        if sc > best_pearson:
            best_pearson, best_alpha, best_loo, best_dual_w = sc, alpha, loo_y, dual_w

    if np.any(nan_y):
        y_em = np.where(nan_y, best_loo, y_tgt)
        y_mean = np.sum(weights[:, None] * y_em, axis=0) / w_sum
        yw_em = sqrt_w[:, None] * (y_em - y_mean[None, :])
        inv_eig = 1.0 / (evals + best_alpha)
        best_dual_w = evecs @ (inv_eig[:, None] * (evecs.T @ yw_em))

    w_primal = xw.T @ best_dual_w
    bias = y_mean - x_mean @ w_primal
    return w_primal, bias, best_loo


def build_per_source_loo_ridge(
    meta_use: pd.DataFrame,
    meta_va: pd.DataFrame,
    meta_te: pd.DataFrame,
    x_tr: np.ndarray,
    x_imp_tr: np.ndarray,
    x_imp_full: np.ndarray,
    by_gene_tr: dict[str, dict[str, tuple[int, float]]],
    by_gene_full: dict[str, dict[str, tuple[int, float]]],
    scored_col_idx: np.ndarray,
    scored_genes: list[str],
    alpha_grid: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    n_sc = len(scored_genes)
    pair_wb: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    loo_lookup: dict[tuple[str, str, str], np.ndarray] = {}

    for t_line in ALL_LINES:
        for s_line in ALL_LINES:
            if s_line == t_line:
                continue
            s_rows, t_rows, genes_p, w_list = [], [], [], []
            for g, recs in by_gene_tr.items():
                if s_line in recs and t_line in recs:
                    sr, s_nc = recs[s_line]
                    tr_r, t_nc = recs[t_line]
                    s_rows.append(sr)
                    t_rows.append(tr_r)
                    genes_p.append(g)
                    w_list.append(math.sqrt((s_nc / (s_nc + 30.0)) * (t_nc / (t_nc + 30.0))))
            if len(s_rows) < 40:
                continue
            wp, bp, best_loo = solve_dual_ridge_with_loo(
                x_imp_tr[s_rows],
                x_tr[t_rows][:, scored_col_idx].astype(np.float64),
                np.asarray(w_list, dtype=np.float64),
                alpha_grid,
                genes_p,
                scored_genes,
            )
            pair_wb[(s_line, t_line)] = (wp, bp)
            loo_z = row_zscore_np(best_loo)
            for idx_p, g in enumerate(genes_p):
                loo_lookup[(s_line, t_line, g)] = loo_z[idx_p].astype(np.float32)

    def pack_ridge(
        meta_df: pd.DataFrame,
        by_gene_src: dict[str, dict[str, tuple[int, float]]],
        x_imp_src: np.ndarray,
        is_train: bool,
    ) -> np.ndarray:
        out = np.zeros((len(meta_df), 6, n_sc), dtype=np.float32)
        for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
            t_ln, sg = str(t_line), str(g)
            recs = by_gene_src.get(sg)
            if not recs:
                continue
            for s_ln, (sr, _) in recs.items():
                if s_ln == t_ln:
                    continue
                if is_train and (s_ln, t_ln, sg) in loo_lookup:
                    out[i, a2i[s_ln]] = loo_lookup[(s_ln, t_ln, sg)]
                elif (s_ln, t_ln) in pair_wb:
                    wp, bp = pair_wb[(s_ln, t_ln)]
                    pred = x_imp_src[sr] @ wp + bp
                    pc = pred - float(np.mean(pred))
                    out[i, a2i[s_ln]] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)
        return out

    return (
        pack_ridge(meta_use, by_gene_tr, x_imp_tr, is_train=True),
        pack_ridge(meta_va, by_gene_tr, x_imp_tr, is_train=False),
        pack_ridge(meta_te, by_gene_full, x_imp_full, is_train=False),
    )


def apply_line_subset_dropout(
    src_mask: torch.Tensor, p_row: float = 0.55, p_drop: float = 0.35
) -> torch.Tensor:
    n_obs = src_mask.sum(dim=1, keepdim=True)
    can_drop = (n_obs >= 2.0) & (torch.rand((src_mask.shape[0], 1), device=src_mask.device) < p_row)
    keep_draw = (torch.rand_like(src_mask) >= p_drop).to(src_mask.dtype)
    new_mask = torch.where(can_drop, src_mask * keep_draw, src_mask)
    all_dropped = (new_mask.sum(dim=1, keepdim=True) < 0.5) & (n_obs >= 1.0)
    if torch.any(all_dropped):
        rand_scores = torch.rand_like(src_mask) * src_mask - (1.0 - src_mask)
        best_idx = rand_scores.argmax(dim=1, keepdim=True)
        rescue = torch.zeros_like(src_mask).scatter_(1, best_idx, 1.0)
        new_mask = torch.where(all_dropped, rescue, new_mask)
    return new_mask


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.20) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * dim))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g, b = self.film(c).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + g) + b
        h = self.drop(nn.functional.silu(self.fc1(h)))
        h = self.drop(self.fc2(nn.functional.silu(self.norm2(h))))
        return x + h


class LatentDDIMPathwayNet(nn.Module):
    """Cosine-schedule Latent Diffusion (DDIM) in 192-d Biological Pathway Space + u_lm Head."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        base_cond_dim: int,
        latent_dim: int = 192,
        n_scored: int = 500,
        hidden_dim: int = 576,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.d_attn = 96
        self.n_heads = 4
        self.d_head = self.d_attn // self.n_heads

        self.k_proj = nn.Linear(tok_dim, self.d_attn)
        self.v_proj = nn.Linear(tok_dim, self.d_attn)
        self.q_proj = nn.Linear(base_cond_dim + tg_dim, self.d_attn)
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, self.d_attn) * 0.02)
        self.attn_norm = nn.LayerNorm(self.d_attn)

        self.time_emb = SinusoidalTimeEmb(32)
        self.cond_dim = 192
        self.cond_net = nn.Sequential(
            nn.Linear(32 + self.d_attn + tg_dim + base_cond_dim, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        # Denoiser consumes noisy pathway latent z_t + Ridge pathway prior z_prior + raw500 pooled
        self.in_drop = nn.Dropout(0.25)
        self.in_proj = nn.Sequential(
            nn.Linear(latent_dim * 2 + n_scored + self.cond_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.b1 = FiLMResBlock(hidden_dim, self.cond_dim, dropout)
        self.b2 = FiLMResBlock(hidden_dim, self.cond_dim, dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)

        # Predicts clean latent delta_z + direct gene residual + 1D u_lm shift
        self.z_head = nn.Linear(hidden_dim, latent_dim)
        self.gene_res_head = nn.Linear(hidden_dim, n_scored)
        nn.init.zeros_(self.gene_res_head.weight)
        nn.init.zeros_(self.gene_res_head.bias)
        self.c_head = nn.Sequential(nn.Linear(hidden_dim + self.cond_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)

    @staticmethod
    def alpha_bar_cosine(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
        f = torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5).pow(2)
        f0 = math.cos((s / (1.0 + s)) * math.pi * 0.5) ** 2
        return (f / f0).clamp(min=1e-4, max=0.9999)

    def encode_prior(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        src_raw: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        vt_lat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = src_tok.shape[0]
        k = (self.k_proj(src_tok) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(src_tok).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([base_cond, tg_feat], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)
        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        m2d = src_mask.unsqueeze(-1)
        logits = logits.masked_fill(m2d < 0.5, -1e9)
        attn = torch.softmax(logits, dim=1) * m2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ctx = self.attn_norm((attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn))

        w_stat = src_w * src_mask
        w_stat = w_stat / w_stat.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_pool = 0.5 * w_stat + 0.5 * attn.mean(dim=-1)
        y_ridge = row_zscore_torch((w_pool.unsqueeze(-1) * src_ridge).sum(dim=1))
        raw_p = row_zscore_torch((w_pool.unsqueeze(-1) * src_raw).sum(dim=1))
        z_prior = y_ridge @ vt_lat.T  # (B, latent_dim)
        return ctx, y_ridge, z_prior, raw_p

    def predict_z0_and_y(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        ctx: torch.Tensor,
        y_ridge: torch.Tensor,
        z_prior: torch.Tensor,
        raw_p: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        u_lm: torch.Tensor,
        vt_lat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cond_net(torch.cat([self.time_emb(t), ctx, tg_feat, base_cond], dim=-1))
        h = self.in_proj(torch.cat([z_t, z_prior, self.in_drop(raw_p), c], dim=-1))
        h = self.norm_out(self.b2(self.b1(h, c), c))
        z0_hat = z_prior + self.z_head(h)
        y_hat = (z0_hat @ vt_lat) + 0.35 * y_ridge + self.gene_res_head(h) + self.c_head(torch.cat([h, c], dim=-1)) * u_lm
        return z0_hat, y_hat

    @torch.no_grad()
    def sample_mc_ddim(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        src_raw: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        u_lm: torch.Tensor,
        vt_lat: torch.Tensor,
        n_steps: int = 8,
        n_mc: int = 8,
        eta: float = 0.5,
    ) -> torch.Tensor:
        """Monte Carlo average over K=n_mc stochastic DDIM reverse trajectories in pathway space."""
        ctx, y_ridge, z_prior, raw_p = self.encode_prior(
            src_tok, src_mask, src_w, src_ridge, src_raw, tg_feat, base_cond, vt_lat
        )
        bsz = y_ridge.shape[0]
        ts = torch.linspace(0.95, 0.0, n_steps + 1, device=y_ridge.device)

        y_sum = torch.zeros_like(y_ridge)
        # Reproducible MC noise per query batch
        gen = torch.Generator(device=y_ridge.device).manual_seed(42)
        for _ in range(n_mc):
            ab_init = self.alpha_bar_cosine(ts[0])
            z = torch.sqrt(ab_init) * z_prior + torch.sqrt(1.0 - ab_init) * torch.randn(
                z_prior.shape, device=z_prior.device, dtype=z_prior.dtype, generator=gen
            )
            y_last = y_ridge
            for s in range(n_steps):
                t_c = torch.full((bsz,), float(ts[s]), device=z.device, dtype=z.dtype)
                z0_hat, y_last = self.predict_z0_and_y(
                    z, t_c, ctx, y_ridge, z_prior, raw_p, tg_feat, base_cond, u_lm, vt_lat
                )
                if s == n_steps - 1:
                    break
                ab_t = self.alpha_bar_cosine(ts[s])
                ab_prev = self.alpha_bar_cosine(ts[s + 1])
                eps_hat = (z - torch.sqrt(ab_t) * z0_hat) / torch.sqrt((1.0 - ab_t).clamp(min=1e-6))
                sigma = eta * torch.sqrt(((1.0 - ab_prev) / (1.0 - ab_t)) * (1.0 - ab_t / ab_prev).clamp(min=0.0))
                dir_xt = torch.sqrt((1.0 - ab_prev - sigma * sigma).clamp(min=0.0)) * eps_hat
                noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=gen)
                z = torch.sqrt(ab_prev) * z0_hat + dir_xt + sigma * noise
            y_sum += row_zscore_torch(y_last)
        return row_zscore_torch(y_sum / float(n_mc))


def fit_fold_bases(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    scored_col_idx: np.ndarray,
    tg_rank: int = 64,
    tok_rank: int = 96,
    latent_dim: int = 192,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_rn = np.zeros_like(x_imp, dtype=np.float64)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
    _, s_t, vt_tok = randomized_svd(x_rn_c, n_components=tok_rank, random_state=seed)
    v_gene = vt_tok[:tg_rank].T * np.sqrt(np.maximum(s_t[:tg_rank], 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)

    # Orthonormal 192-d target pathway basis on the 500 scored genes (strictly inside fold!)
    y500_z = row_zscore_np(x_imp[:, scored_col_idx])
    _, _, vt_lat = randomized_svd(y500_z, n_components=latent_dim, random_state=seed + 3)

    b_mat = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    b_z = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(b_mat.std(axis=0, keepdims=True), 1e-6)
    tg_emb = np.hstack([v_gene, b_z, np.ones((x_imp.shape[1], 1), dtype=np.float64)]).astype(np.float32)
    return tg_emb, b_mat, vt_tok.astype(np.float32), vt_lat.astype(np.float32)


def build_pack(
    meta_df: pd.DataFrame,
    by_gene: dict[str, dict[str, tuple[int, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    x_mean: np.ndarray,
    vt_tok: np.ndarray,
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    b_mat: np.ndarray,
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    tg_emb: np.ndarray,
    gene_to_col: dict[str, int],
) -> dict[str, np.ndarray]:
    n_rows = len(meta_df)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    n_sc = len(scored_col_idx)
    r_tok = vt_tok.shape[0]

    src_tok = np.zeros((n_rows, 6, r_tok + 4), dtype=np.float32)
    src_raw = np.zeros((n_rows, 6, n_sc), dtype=np.float32)
    src_mask = np.zeros((n_rows, 6), dtype=np.float32)
    src_w = np.zeros((n_rows, 6), dtype=np.float32)
    line_oh = np.zeros((n_rows, 6), dtype=np.float32)
    base3 = np.zeros((n_rows, 3), dtype=np.float32)
    tg_feat = np.zeros((n_rows, tg_emb.shape[1]), dtype=np.float32)
    u_lm = np.zeros((n_rows, n_sc), dtype=np.float32)

    xm_flat = x_mean.ravel()
    for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
        t_ln, sg = str(t_line), str(g)
        line_oh[i, a2i[t_ln]] = 1.0
        u_lm[i] = u_lm_500[t_ln]
        gc_ = gene_to_col.get(sg)
        if gc_ is not None:
            tg_feat[i] = tg_emb[gc_]
            bt = float(baseline_log[t_ln][gc_])
            base3[i] = (bt, bt - float(np.mean(b_mat[gc_])), 1.0)
        recs = by_gene.get(sg)
        if not recs:
            continue
        for s_ln, (sr, nc) in recs.items():
            if s_ln == t_ln:
                continue
            si = a2i[s_ln]
            w = float(nc) / (float(nc) + 30.0)
            if s_ln in EXTRA_LINES:
                w *= 0.65
            v_norm = x_imp[sr] / line_rms[s_ln]
            v5 = v_norm[scored_col_idx]
            v5c = v5 - float(np.mean(v5))
            src_raw[i, si] = (v5c / max(float(np.std(v5c)), 1e-8)).astype(np.float32)
            src_tok[i, si, :r_tok] = ((v_norm - xm_flat) @ vt_tok.T).astype(np.float32)
            src_tok[i, si, r_tok:] = (
                math.log1p(float(nc)) / 7.0,
                math.log1p(float(np.sqrt(np.mean(v_norm * v_norm)))),
                float(np.dot(v_norm, u_lm_6546[s_ln])),
                w,
            )
            src_mask[i, si] = 1.0
            src_w[i, si] = w

    k_obs = src_mask.sum(axis=1, keepdims=True)
    mean_lnc = (src_tok[:, :, r_tok] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
    mean_rms = (src_tok[:, :, r_tok + 1] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
    base_cond = np.hstack([line_oh, base3, src_mask, k_obs / 5.0, mean_lnc, mean_rms]).astype(np.float32)
    return {
        "src_tok": src_tok,
        "src_raw": src_raw,
        "src_mask": src_mask,
        "src_w": src_w,
        "tg_feat": tg_feat,
        "base_cond": base_cond,
        "u_lm": u_lm,
    }


@torch.no_grad()
def predict_jackknife_ddim(
    model: LatentDDIMPathwayNet,
    pack: dict[str, np.ndarray],
    src_ridge: np.ndarray,
    vt_lat_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    n = len(src_ridge)

    def _run_subset(idx_arr: np.ndarray, mask_arr: np.ndarray) -> np.ndarray:
        preds = []
        for st in range(0, len(idx_arr), batch_size):
            sub = idx_arr[st : st + batch_size]
            p = model.sample_mc_ddim(
                torch.from_numpy(pack["src_tok"][sub]).to(device),
                torch.from_numpy(mask_arr[st : st + batch_size]).to(device),
                torch.from_numpy(pack["src_w"][sub]).to(device),
                torch.from_numpy(src_ridge[sub]).to(device),
                torch.from_numpy(pack["src_raw"][sub]).to(device),
                torch.from_numpy(pack["tg_feat"][sub]).to(device),
                torch.from_numpy(pack["base_cond"][sub]).to(device),
                torch.from_numpy(pack["u_lm"][sub]).to(device),
                vt_lat_t,
                n_steps=8,
                n_mc=8,
                eta=0.5,
            )
            preds.append(p.cpu().numpy().astype(np.float64))
        return np.vstack(preds)

    base_mask = pack["src_mask"]
    p_full = _run_subset(np.arange(n), base_mask)
    multi = base_mask.sum(axis=1) >= 2.0
    if not np.any(multi):
        return row_zscore_np(p_full)

    jk_sum = np.zeros_like(p_full)
    jk_cnt = np.zeros((n, 1), dtype=np.float64)
    for s_i in range(6):
        has_s = multi & (base_mask[:, s_i] > 0.5)
        if not np.any(has_s):
            continue
        idx_s = np.where(has_s)[0]
        m_sub = base_mask[idx_s].copy()
        m_sub[:, s_i] = 0.0
        jk_sum[idx_s] += _run_subset(idx_s, m_sub)
        jk_cnt[idx_s] += 1.0

    jk_avg = np.where(jk_cnt > 0, jk_sum / np.maximum(jk_cnt, 1.0), p_full)
    return row_zscore_np(np.where(jk_cnt > 0, 0.65 * p_full + 0.35 * jk_avg, p_full))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 34: LatentDDIM_PathwayDiffusion | device={device} ===", flush=True)

    data_dir = find_data_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=1)
    base_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")

    gene_cols = [c for c in train_df.columns if c not in META_COLS]
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    g2c = {g: i for i, g in enumerate(gene_cols)}
    scored_col_idx = np.array([g2c[g] for g in scored_genes], dtype=np.int64)
    n_sc = len(scored_genes)

    meta_df = train_df[list(META_COLS)].reset_index(drop=True)
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32)
    del train_df

    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(np.maximum(base_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
        for ln in ALL_LINES
    }
    u_lm_6546, u_lm_500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u_lm_6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx]
        v5c = v5 - float(v5.mean())
        u_lm_500[ln] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)

    x_imp_full = x_all.astype(np.float64).copy()
    line_rms_full: dict[str, float] = {}
    for ln in ALL_LINES:
        rows = np.where(meta_df["line"].to_numpy() == ln)[0]
        sub = x_imp_full[rows]
        cm = np.nanmean(sub, axis=0)
        cm = np.where(np.isnan(cm), 0.0, cm)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            sub[nan_m] = np.take(cm, np.where(nan_m)[1])
            x_imp_full[rows] = sub
        line_rms_full[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)
    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for idx_r, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    n_splits, n_seeds, n_epochs, swa_start, batch_size, latent_dim = 10, 4, 115, 82, 192, 192

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step34"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"

    target_folds_env = os.environ.get("STEP34_FOLDS", "").strip()
    target_folds = (
        {int(x) for x in target_folds_env.split(",") if x.strip()}
        if target_folds_env
        else set(range(n_splits))
    )

    val_idx_list, fold_id_list, k_scored_list, oof_list, var_list = [], [], [], [], []
    te_accum = np.zeros((len(test_df), n_sc), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        ckpt_path = ckpt_dir / f"fold_{fold_id:02d}.npz"
        if ckpt_path.exists():
            ck = np.load(ckpt_path)
            val_idx_list.append(ck["val_idx"])
            fold_id_list.append(ck["fold_ids"])
            k_scored_list.append(ck["k_scored"])
            oof_list.append(ck["va_ens"])
            var_list.append(ck["var_va"])
            te_accum += ck["te_fold"] / n_splits
            print(f"Fold {fold_id:02d}: resumed from checkpoint {ckpt_path}", flush=True)
            continue
        if fold_id not in target_folds:
            continue
        x_tr = x_all[tr_idx]

        x_imp_tr = x_tr.astype(np.float64).copy()
        line_rows_tr: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
        line_rms_tr: dict[str, float] = {}
        for ln in ALL_LINES:
            rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
            line_rows_tr[ln] = rows.tolist()
            sub = x_imp_tr[rows]
            cm = np.nanmean(sub, axis=0)
            cm = np.where(np.isnan(cm), 0.0, cm)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                sub[nan_m] = np.take(cm, np.where(nan_m)[1])
                x_imp_tr[rows] = sub
            line_rms_tr[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)

        by_gene_tr: dict[str, dict[str, tuple[int, float]]] = {}
        for idx_r, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene_tr.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

        use_pos = np.where(
            np.array(
                [any(s != str(ln) for s in by_gene_tr.get(str(g), {})) for ln, g in zip(meta_tr["line"], meta_tr["target_gene"])],
                dtype=bool,
            )
        )[0]
        meta_use = meta_tr.iloc[use_pos].reset_index(drop=True)

        tg_emb, b_mat, vt_tok, vt_lat = fit_fold_bases(
            x_imp_tr, line_rows_tr, baseline_log, scored_col_idx, latent_dim=latent_dim, seed=42 + fold_id
        )
        x_mean_tr = np.mean(
            np.vstack([x_imp_tr[line_rows_tr[ln]] / line_rms_tr[ln] for ln in ALL_LINES if line_rows_tr[ln]]),
            axis=0,
            keepdims=True,
        )

        ridge_tr, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )
        pack_tr = build_pack(
            meta_use, by_gene_tr, x_imp_tr, line_rms_tr, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_va = build_pack(
            meta_va, by_gene_tr, x_imp_tr, line_rms_tr, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_te = build_pack(
            test_df, by_gene_full, x_imp_full, line_rms_full, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )

        y_tr_raw = x_tr[use_pos][:, scored_col_idx].astype(np.float32)
        y_mask_tr = ~np.isnan(y_tr_raw)
        sg2i = {g: i for i, g in enumerate(scored_genes)}
        for i, g in enumerate(meta_use["target_gene"]):
            si = sg2i.get(str(g))
            if si is not None:
                y_mask_tr[i, si] = False
        y_tr_zero = np.where(y_mask_tr, y_tr_raw, 0.0).astype(np.float32)
        y_tr_norm = np.zeros_like(y_tr_zero)
        for i in range(len(y_tr_zero)):
            m = y_mask_tr[i]
            if m.sum() >= 2:
                v = y_tr_zero[i, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    y_tr_norm[i, m] = vc / sd
        z_target_tr = (y_tr_norm @ vt_lat.T).astype(np.float32)

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)

        n_use = len(meta_use)
        ridge_pool_tr = np.sum(pack_tr["src_w"][:, :, None] * ridge_tr, axis=1) / np.maximum(
            pack_tr["src_w"].sum(axis=1, keepdims=True), 1e-6
        )
        rp_u = row_zscore_np(ridge_pool_tr).astype(np.float32)
        nn_idx = np.zeros((n_use, 20), dtype=np.int64)
        for ln in ALL_LINES:
            rows_l = np.where(meta_use["line"].to_numpy() == ln)[0]
            if len(rows_l) < 2:
                continue
            sim = rp_u[rows_l] @ rp_u[rows_l].T
            np.fill_diagonal(sim, -1e9)
            k_nn = min(20, len(rows_l) - 1)
            top_l = np.argpartition(-sim, kth=k_nn - 1, axis=1)[:, :k_nn]
            for j, r_orig in enumerate(rows_l):
                nn_idx[r_orig, :k_nn] = rows_l[top_l[j]]
                if k_nn < 20:
                    nn_idx[r_orig, k_nn:] = rows_l[top_l[j, 0]]

        t_src_tok = torch.from_numpy(pack_tr["src_tok"]).to(device)
        t_src_raw = torch.from_numpy(pack_tr["src_raw"]).to(device)
        t_src_mask = torch.from_numpy(pack_tr["src_mask"]).to(device)
        t_src_w = torch.from_numpy(pack_tr["src_w"]).to(device)
        t_src_ridge = torch.from_numpy(ridge_tr).to(device)
        t_tg_feat = torch.from_numpy(pack_tr["tg_feat"]).to(device)
        t_base_cond = torch.from_numpy(pack_tr["base_cond"]).to(device)
        t_u_lm = torch.from_numpy(pack_tr["u_lm"]).to(device)
        t_y_zero = torch.from_numpy(y_tr_zero).to(device)
        t_z_tgt = torch.from_numpy(z_target_tr).to(device)
        t_y_mask = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w_tr = torch.from_numpy(w_tr).to(device)
        t_nn_idx = torch.from_numpy(nn_idx).to(device)
        vt_lat_t = torch.from_numpy(vt_lat).to(device)

        va_seeds, te_seeds = [], []
        for s_i in range(n_seeds):
            seed_cur = 3000 + fold_id * 41 + s_i * 127
            torch.manual_seed(seed_cur)
            np.random.seed(seed_cur)

            model = LatentDDIMPathwayNet(
                tok_dim=pack_tr["src_tok"].shape[-1],
                tg_dim=pack_tr["tg_feat"].shape[-1],
                base_cond_dim=pack_tr["base_cond"].shape[-1],
                latent_dim=latent_dim,
                n_scored=n_sc,
                hidden_dim=576,
                dropout=0.22,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=0.07)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=8e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            swa_state: dict[str, torch.Tensor] | None = None
            swa_n = 0

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    bsz_c = len(idx)

                    s_tok = t_src_tok[idx]
                    s_raw = t_src_raw[idx]
                    # Exp A5: Synthetic mini-pseudobulk source noise injection during training
                    s_raw = s_raw + 0.18 * torch.randn_like(s_raw)
                    s_tok = s_tok.clone()
                    s_tok[:, :, :-4] = s_tok[:, :, :-4] + 0.10 * torch.randn_like(s_tok[:, :, :-4])
                    s_mask = apply_line_subset_dropout(t_src_mask[idx], p_row=0.55, p_drop=0.35)
                    s_w = t_src_w[idx]
                    s_ridge = t_src_ridge[idx]
                    tg_f = t_tg_feat[idx]
                    b_cond = t_base_cond[idx]
                    u_b = t_u_lm[idx]
                    y_z = t_y_zero[idx]
                    z_tgt = t_z_tgt[idx]
                    y_m = t_y_mask[idx]
                    w_b = t_w_tr[idx]

                    do_mix = torch.rand((bsz_c,), device=device) < 0.30
                    if torch.any(do_mix):
                        mi = torch.where(do_mix)[0]
                        nn_col = torch.randint(0, 20, (len(mi),), device=device)
                        nb = t_nn_idx[idx[mi], nn_col]
                        lam = torch.empty((len(mi), 1), device=device).uniform_(0.65, 0.90)
                        lam3 = lam.unsqueeze(-1)
                        s_tok, s_raw, s_ridge = s_tok.clone(), s_raw.clone(), s_ridge.clone()
                        tg_f, y_z, z_tgt, y_m = tg_f.clone(), y_z.clone(), z_tgt.clone(), y_m.clone()
                        s_tok[mi] = lam3 * s_tok[mi] + (1.0 - lam3) * t_src_tok[nb]
                        s_raw[mi] = lam3 * s_raw[mi] + (1.0 - lam3) * t_src_raw[nb]
                        s_ridge[mi] = lam3 * s_ridge[mi] + (1.0 - lam3) * t_src_ridge[nb]
                        tg_f[mi] = lam * tg_f[mi] + (1.0 - lam) * t_tg_feat[nb]
                        y_z[mi] = lam * y_z[mi] + (1.0 - lam) * t_y_zero[nb]
                        z_tgt[mi] = lam * z_tgt[mi] + (1.0 - lam) * t_z_tgt[nb]
                        y_m[mi] = y_m[mi] * t_y_mask[nb]

                    t_cur = torch.rand((bsz_c,), device=device) * 0.95
                    ab = model.alpha_bar_cosine(t_cur)[:, None]
                    z_t = torch.sqrt(ab) * z_tgt + torch.sqrt(1.0 - ab) * torch.randn_like(z_tgt)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        ctx, y_ridge, z_prior, raw_p = model.encode_prior(
                            s_tok, s_mask, s_w, s_ridge, s_raw, tg_f, b_cond, vt_lat_t
                        )
                        z0_hat, y_hat = model.predict_z0_and_y(
                            z_t, t_cur, ctx, y_ridge, z_prior, raw_p, tg_f, b_cond, u_b, vt_lat_t
                        )
                        l_pear = masked_pearson_loss(y_hat.float(), y_z, y_m, w_b)
                        l_lat = (((z0_hat.float() - z_tgt) ** 2).mean(dim=1) * w_b).sum() / w_b.sum().clamp(min=1e-6)
                        loss = l_pear + 0.08 * l_lat
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                if ep >= swa_start:
                    if swa_state is None:
                        swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                        swa_n = 1
                    else:
                        swa_n += 1
                        for k, v in model.state_dict().items():
                            swa_state[k] += (v.detach().float() - swa_state[k]) / swa_n

            if swa_state is not None:
                model.load_state_dict({k: v.to(dtype=model.state_dict()[k].dtype) for k, v in swa_state.items()})
            model.eval()
            va_seeds.append(predict_jackknife_ddim(model, pack_va, ridge_va, vt_lat_t, device))
            te_seeds.append(predict_jackknife_ddim(model, pack_te, ridge_te, vt_lat_t, device))

        va_stack = np.stack(va_seeds, axis=0)
        va_ens = row_zscore_np(np.mean(va_stack, axis=0))
        var_va = np.mean(np.var(va_stack, axis=0), axis=1)
        te_fold = row_zscore_np(np.mean(np.stack(te_seeds, axis=0), axis=0))
        te_accum += te_fold / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_f, _ = score_pearson(y_va_true, va_ens, tg_va, scored_genes)
        sc_s0, _ = score_pearson(y_va_true, va_seeds[0], tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array([int(tr_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64)
        f_ids = np.full(len(va_idx), fold_id, dtype=np.int64)

        np.savez_compressed(
            ckpt_path,
            val_idx=va_idx,
            fold_ids=f_ids,
            k_scored=k_sc_va,
            va_ens=va_ens.astype(np.float32),
            var_va=var_va.astype(np.float32),
            te_fold=te_fold.astype(np.float32),
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(f_ids)
        k_scored_list.append(k_sc_va)
        oof_list.append(va_ens)
        var_list.append(var_va)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): seed0={sc_s0:.5f} | {n_seeds}-seed MC-DDIM+TTA={sc_f:.5f}",
            flush=True,
        )

    if len(val_idx_list) < n_splits:
        print(f"Chunk complete ({len(val_idx_list)}/{n_splits} folds saved in {ckpt_dir}).", flush=True)
        return

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_all = np.vstack(oof_list)[order]
    var_all = np.concatenate(var_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    sc_all, pe_all = score_pearson(y_oof_true, oof_all, meta_oof["target_gene"].tolist(), scored_genes)
    per_line = {ln: round(float(np.mean(pe_all[meta_oof["line"].to_numpy() == ln])), 5) for ln in SCORED_LINES}

    print(f"\n=== Step 34 LatentDDIM Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} LatentDDIM nets + MC-8 + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step34_gpu_latent_ddim_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_all.astype(np.float32),
        pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_latent_ddim.json").write_text(
        json.dumps({"step34_latent_ddim": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat(
        [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)],
        axis=1,
    )
    sub_path = out_dir / "SUB-055_step34_gpu_latent_ddim.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

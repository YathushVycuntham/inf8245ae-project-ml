"""Kaggle T4 GPU Trainer — Steps 24 & 25: Self-Conditioned Flow/Diffusion Bridges (SVD + Raw-6546).

Upgrades Step 22's Conditional Flow/Diffusion Bridge by fixing multi-step exposure bias via
AlphaFold2/Bit-Diffusion-style Self-Conditioning (50% of training batches condition on the
network's own no-grad t=0 draft y_self alongside the Brownian bridge state y_t), AND saves
BOTH 1-step and 3-step self-conditioned ODE predictions:
  - Model N (Step 24a & 24b, 10 folds x 8 seeds x 165 ep = 80 nets):
      ``SelfCondFlowBridge-SVD`` — saves BOTH:
        * ``step24a_gpu_sc_flow_1step`` (1-step direct denoising from LOO Ridge + Jackknife TTA)
        * ``step24b_gpu_sc_flow_3step`` (3-step self-conditioned ODE refinement + Jackknife TTA)
  - Model O (Step 25, 10 folds x 6 seeds x 160 ep = 60 nets):
      ``SelfCondFlowBridge-Raw6546`` — first Conditional Flow/Diffusion Bridge operating
      directly on uncompressed Raw-6546 genes + 6-line Cross-Attention + u_line subspace head
      (3-step self-conditioned ODE refinement + Jackknife TTA).

Matches ``knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)`` bit-for-bit.
"""

from __future__ import annotations

import copy
import json
import math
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
    for root in (Path("/kaggle/input"), Path("data/raw")):
        if root.exists():
            for path in root.rglob("test.csv"):
                return path.parent
    raise FileNotFoundError("Could not locate test.csv under /kaggle/input or data/raw.")


def make_cross_line_folds(
    meta_df: pd.DataFrame,
    n_splits: int = 10,
    seed: int = 42,
) -> np.ndarray:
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

    rng = np.random.default_rng(seed)
    multi_genes.sort(key=lambda x: (-x[0], x[1]))
    ordered_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for m_val in sorted({g[0] for g in multi_genes}, reverse=True):
        bucket = [g for g in multi_genes if g[0] == m_val]
        perm = rng.permutation(len(bucket))
        ordered_genes.extend(bucket[i] for i in perm)

    for _, _, items in ordered_genes:
        used_folds: set[int] = set()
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


def score_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        mask = ~np.isnan(y_true[i])
        s_idx = gene_to_idx.get(target_genes[i])
        if s_idx is not None:
            mask[s_idx] = False
        yt = y_true[i, mask]
        yp = y_pred[i, mask]
        if yt.size < 2:
            scores[i] = 0.0
            continue
        yt_c = yt - yt.mean()
        yp_c = yp - yp.mean()
        denom = np.sqrt(np.dot(yt_c, yt_c) * np.dot(yp_c, yp_c))
        scores[i] = float(np.dot(yt_c, yp_c) / denom) if denom > 1e-12 else 0.0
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


def masked_pearson_mse_loss(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    y_norm: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    mse_weight: float = 0.10,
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
    l_p = 1.0 - r
    if mse_weight > 0.0:
        l_m = (((pred - y_norm) ** 2) * mask).sum(dim=1) / m_sum.squeeze(1)
        row_loss = l_p + mse_weight * l_m
    else:
        row_loss = l_p
    return (row_loss * weights).sum() / weights.sum().clamp(min=eps)


def fast_masked_pearson_mean_np(
    yt_mask: np.ndarray,
    yt_c: np.ndarray,
    yt_norm: np.ndarray,
    yt_cnt: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    yp = np.where(yt_mask, y_pred, 0.0)
    yp_mean = np.sum(yp, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yp_c = np.where(yt_mask, yp - yp_mean, 0.0)
    yp_norm = np.sqrt(np.sum(yp_c * yp_c, axis=1))
    denom = yt_norm * yp_norm
    valid = (yt_cnt >= 2.0) & (denom > 1e-12)
    r = np.zeros(len(yt_cnt), dtype=np.float64)
    r[valid] = np.sum(yt_c[valid] * yp_c[valid], axis=1) / denom[valid]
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
    y_valid_w = np.where(nan_y, 0.0, weights[:, None])
    y_col_den = np.maximum(np.sum(y_valid_w, axis=0), 1e-8)
    y_mean = np.sum(np.where(nan_y, 0.0, weights[:, None] * y_tgt), axis=0) / y_col_den
    y_filled = np.where(nan_y, y_mean[None, :], y_tgt)
    y_c = y_filled - y_mean[None, :]

    xw = sqrt_w[:, None] * x_c
    yw = sqrt_w[:, None] * y_c
    gram = xw @ xw.T
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    qt_yw = evecs.T @ yw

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

    best_alpha = alpha_grid[0]
    best_pearson = -np.inf
    best_loo = np.zeros_like(y_tgt)
    best_dual_w = np.zeros_like(yw)

    for alpha in alpha_grid:
        inv_eig = 1.0 / (evals + alpha)
        shrink = evals * inv_eig
        h_diag = np.sum((evecs**2) * shrink[None, :], axis=1)
        h_denom = np.maximum(1.0 - h_diag, 1e-6)
        dual_w = evecs @ (inv_eig[:, None] * qt_yw)
        yw_hat = evecs @ (shrink[:, None] * qt_yw)
        loo_yw = yw - (yw - yw_hat) / h_denom[:, None]
        loo_y = loo_yw / sqrt_w[:, None] + y_mean[None, :]
        sc = fast_masked_pearson_mean_np(yt_mask, yt_c, yt_norm, yt_cnt, loo_y)
        if sc > best_pearson:
            best_pearson = sc
            best_alpha = alpha
            best_loo = loo_y
            best_dual_w = dual_w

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
    x_imp: np.ndarray,
    by_gene: dict[str, dict[str, tuple[int, float]]],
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
            for g, recs in by_gene.items():
                if s_line in recs and t_line in recs:
                    sr, s_nc = recs[s_line]
                    tr_r, t_nc = recs[t_line]
                    s_rows.append(sr)
                    t_rows.append(tr_r)
                    genes_p.append(g)
                    w_s = float(s_nc) / (float(s_nc) + 30.0)
                    w_t = float(t_nc) / (float(t_nc) + 30.0)
                    w_list.append(math.sqrt(w_s * w_t))
            if len(s_rows) < 40:
                continue
            x_s = x_imp[s_rows]
            y_t = x_tr[t_rows][:, scored_col_idx].astype(np.float64)
            w_p = np.asarray(w_list, dtype=np.float64)
            wp, bp, best_loo = solve_dual_ridge_with_loo(
                x_s, y_t, w_p, alpha_grid, genes_p, scored_genes
            )
            pair_wb[(s_line, t_line)] = (wp, bp)
            loo_z = row_zscore_np(best_loo)
            for idx_p, g in enumerate(genes_p):
                loo_lookup[(s_line, t_line, g)] = loo_z[idx_p].astype(np.float32)

    def pack_ridge(meta_df: pd.DataFrame, is_train: bool) -> np.ndarray:
        out = np.zeros((len(meta_df), 6, n_sc), dtype=np.float32)
        for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
            t_ln, sg = str(t_line), str(g)
            recs = by_gene.get(sg)
            if not recs:
                continue
            for s_ln, (sr, _) in recs.items():
                if s_ln == t_ln:
                    continue
                if is_train and (s_ln, t_ln, sg) in loo_lookup:
                    out[i, a2i[s_ln]] = loo_lookup[(s_ln, t_ln, sg)]
                elif (s_ln, t_ln) in pair_wb:
                    wp, bp = pair_wb[(s_ln, t_ln)]
                    pred = x_imp[sr] @ wp + bp
                    pc = pred - float(np.mean(pred))
                    out[i, a2i[s_ln]] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)
        return out

    return (
        pack_ridge(meta_use, is_train=True),
        pack_ridge(meta_va, is_train=False),
        pack_ridge(meta_te, is_train=False),
    )


def apply_line_subset_dropout(
    src_mask: torch.Tensor,
    p_row: float = 0.55,
    p_drop: float = 0.35,
) -> torch.Tensor:
    n_obs = src_mask.sum(dim=1, keepdim=True)
    can_drop = (n_obs >= 2.0) & (
        torch.rand((src_mask.shape[0], 1), device=src_mask.device) < p_row
    )
    keep_draw = (torch.rand_like(src_mask) >= p_drop).to(src_mask.dtype)
    new_mask = torch.where(can_drop, src_mask * keep_draw, src_mask)
    all_dropped = (new_mask.sum(dim=1, keepdim=True) < 0.5) & (n_obs >= 1.0)
    if torch.any(all_dropped):
        rand_scores = torch.rand_like(src_mask) * src_mask - (1.0 - src_mask)
        best_idx = rand_scores.argmax(dim=1, keepdim=True)
        rescue = torch.zeros_like(src_mask).scatter_(1, best_idx, 1.0)
        new_mask = torch.where(all_dropped, rescue, new_mask)
    return new_mask


class FiLMResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + gamma) + beta
        h = self.drop(self.act(self.fc1(h)))
        h = self.drop(self.fc2(self.act(self.norm2(h))))
        return x + h


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        ang = t * freqs.unsqueeze(0) * 10.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.mlp(emb)


class SelfCondFlowBridgeSVD(nn.Module):
    """Self-Conditioned Rectified Flow / Diffusion Bridge (SVD + 6-Line Cross-Attn)."""

    def __init__(
        self,
        line_feat_dim: int,
        base_in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        d_attn: int = 128,
        n_heads: int = 4,
        t_dim: int = 64,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.d_attn = d_attn

        self.time_emb = SinusoidalTimeEmb(t_dim)
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, d_attn) * 0.02)
        self.k_proj = nn.Linear(line_feat_dim, d_attn)
        self.v_proj = nn.Linear(line_feat_dim, d_attn)
        self.q_proj = nn.Sequential(
            nn.Linear(cond_dim + 71, d_attn),
            nn.LayerNorm(d_attn),
            nn.SiLU(),
            nn.Linear(d_attn, d_attn),
        )
        self.attn_norm = nn.LayerNorm(d_attn)

        self.yt_drop = nn.Dropout(0.15)
        self.base_drop = nn.Dropout(0.12)
        # Takes [y_t (500), y_self (500), y_0 (500), x_base, ctx]
        self.in_proj = nn.Sequential(
            nn.Linear(3 * n_scored + base_in_dim + d_attn, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        cond_t_dim = cond_dim + t_dim
        self.b1 = FiLMResBlock(hidden_dim, cond_t_dim, dropout)
        self.b2 = FiLMResBlock(hidden_dim, cond_t_dim, dropout)
        self.b3 = FiLMResBlock(hidden_dim, cond_t_dim, dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_scored = nn.Linear(bottleneck_dim, n_scored)
        self.head_aux = nn.Linear(bottleneck_dim, aux_dim)
        self.c_head = nn.Sequential(
            nn.Linear(bottleneck_dim + cond_t_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)

    def encode_context(
        self,
        line_tokens: torch.Tensor,
        line_mask: torch.Tensor,
        tg_prior: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        bsz = line_tokens.shape[0]
        k = (self.k_proj(line_tokens) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(line_tokens).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([cond, tg_prior], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)
        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        mask_2d = line_mask.unsqueeze(-1)
        logits = logits.masked_fill(mask_2d < 0.5, -1e9)
        attn = torch.softmax(logits, dim=1) * mask_2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        return self.attn_norm((attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn))

    def denoise_from_ctx(
        self,
        y_t: torch.Tensor,
        y_self: torch.Tensor,
        t: torch.Tensor,
        y_0: torch.Tensor,
        x_base: torch.Tensor,
        ctx: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_t = torch.cat([cond, self.time_emb(t)], dim=-1)
        inp = torch.cat(
            [self.yt_drop(y_t), self.yt_drop(y_self), y_0, self.base_drop(x_base), ctx], dim=-1
        )
        h = self.in_proj(inp)
        h = self.b3(self.b2(self.b1(h, cond_t), cond_t), cond_t)
        b = self.bottleneck(self.norm_out(h))
        y1_hat = self.head_scored(b) + self.c_head(torch.cat([b, cond_t], dim=-1)) * u_lm
        return y1_hat, self.head_aux(b)


class SelfCondFlowBridgeRaw6546(nn.Module):
    """Self-Conditioned Rectified Flow / Diffusion Bridge directly on Raw-6546 genes!"""

    def __init__(
        self,
        line_feat_dim: int,
        raw_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        d_attn: int = 128,
        n_heads: int = 4,
        t_dim: int = 64,
        hidden_dim: int = 768,
        bottleneck_dim: int = 384,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.d_attn = d_attn

        self.time_emb = SinusoidalTimeEmb(t_dim)
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, d_attn) * 0.02)
        self.k_proj = nn.Linear(line_feat_dim, d_attn)
        self.v_proj = nn.Linear(line_feat_dim, d_attn)
        self.q_proj = nn.Sequential(
            nn.Linear(cond_dim + 71, d_attn),
            nn.LayerNorm(d_attn),
            nn.SiLU(),
            nn.Linear(d_attn, d_attn),
        )
        self.attn_norm = nn.LayerNorm(d_attn)

        self.raw_drop = nn.Dropout(0.55)
        self.raw_enc = nn.Sequential(
            nn.Linear(raw_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
        )
        self.yt_drop = nn.Dropout(0.15)
        self.in_proj = nn.Sequential(
            nn.Linear(3 * n_scored + 512 + 71 + cond_dim + d_attn, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        cond_t_dim = cond_dim + t_dim
        self.b1 = FiLMResBlock(hidden_dim, cond_t_dim, dropout)
        self.b2 = FiLMResBlock(hidden_dim, cond_t_dim, dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_scored = nn.Linear(bottleneck_dim, n_scored)
        self.head_aux = nn.Linear(bottleneck_dim, aux_dim)
        self.c_head = nn.Sequential(
            nn.Linear(bottleneck_dim + cond_t_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)

    def encode_raw_and_ctx(
        self,
        line_tokens: torch.Tensor,
        line_mask: torch.Tensor,
        static_w: torch.Tensor,
        raw_per_src: torch.Tensor,
        tg_prior: torch.Tensor,
        cond: torch.Tensor,
        t_xm: torch.Tensor,
        t_raw_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = line_tokens.shape[0]
        k = (self.k_proj(line_tokens) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(line_tokens).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([cond, tg_prior], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)
        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        mask_2d = line_mask.unsqueeze(-1)
        logits = logits.masked_fill(mask_2d < 0.5, -1e9)
        attn = torch.softmax(logits, dim=1) * mask_2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ctx = self.attn_norm((attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn))

        w_stat = static_w * line_mask
        w_stat = w_stat / w_stat.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_pool = 0.5 * w_stat + 0.5 * attn.mean(dim=-1)
        raw_pooled = (w_pool.unsqueeze(-1) * raw_per_src).sum(dim=1)
        raw_s = (raw_pooled - t_xm) / t_raw_std
        if self.training:
            raw_s = raw_s + 0.10 * torch.randn_like(raw_s)
        h_raw = self.raw_enc(self.raw_drop(raw_s))
        return h_raw, ctx

    def denoise_from_enc(
        self,
        y_t: torch.Tensor,
        y_self: torch.Tensor,
        t: torch.Tensor,
        y_0: torch.Tensor,
        h_raw: torch.Tensor,
        tg_prior: torch.Tensor,
        ctx: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond_t = torch.cat([cond, self.time_emb(t)], dim=-1)
        inp = torch.cat(
            [self.yt_drop(y_t), self.yt_drop(y_self), y_0, h_raw, tg_prior, cond, ctx], dim=-1
        )
        h = self.in_proj(inp)
        h = self.b2(self.b1(h, cond_t), cond_t)
        b = self.bottleneck(self.norm_out(h))
        y1_hat = self.head_scored(b) + self.c_head(torch.cat([b, cond_t], dim=-1)) * u_lm
        return y1_hat, self.head_aux(b)


def fit_tg_and_tok_basis(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    tg_rank: int = 64,
    tok_rank: int = 96,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rn = np.zeros_like(x_imp, dtype=np.float64)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
    _, _, vt_tok = randomized_svd(x_rn_c, n_components=tok_rank, random_state=seed)

    n_genes = x_imp.shape[1]
    _, s_g, vt_g = randomized_svd(x_rn_c, n_components=tg_rank, random_state=seed)
    v_gene = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)

    b_mat = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    b_z = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(
        b_mat.std(axis=0, keepdims=True), 1e-6
    )
    tg_emb = np.hstack([v_gene, b_z, np.ones((n_genes, 1), dtype=np.float64)]).astype(np.float32)
    return tg_emb, b_mat, vt_tok.astype(np.float32)


def build_raw_agg(
    meta_df: pd.DataFrame,
    by_gene: dict[str, dict[str, tuple[int, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    n_rows, n_genes = len(meta_df), x_imp.shape[1]
    x_agg = np.zeros((n_rows, n_genes), dtype=np.float64)
    has_src = np.zeros(n_rows, dtype=bool)
    lines = meta_df["line"].to_numpy()
    genes = meta_df["target_gene"].to_numpy()
    for i in range(n_rows):
        t_line, gene = str(lines[i]), str(genes[i])
        recs = by_gene.get(gene)
        if not recs:
            continue
        acc = np.zeros(n_genes, dtype=np.float64)
        w_sum = 0.0
        for s_line, (r_idx, nc) in recs.items():
            if s_line == t_line:
                continue
            w = float(nc) / (float(nc) + 30.0)
            if s_line in EXTRA_LINES:
                w *= 0.65
            acc += w * (x_imp[r_idx] / line_rms[s_line])
            w_sum += w
        if w_sum > 0.0:
            x_agg[i] = acc / w_sum
            has_src[i] = True
    return x_agg, has_src


def build_per_source_pack(
    meta_df: pd.DataFrame,
    by_gene: dict[str, dict[str, tuple[int, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    x_mean: np.ndarray,
    vt_in: np.ndarray,
    vt_tok: np.ndarray,
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    b_mat: np.ndarray,
    line_mean_unit: dict[str, np.ndarray],
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    tg_emb: np.ndarray,
    gene_to_col: dict[str, int],
) -> tuple[np.ndarray, ...]:
    n_rows = len(meta_df)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    r_in = vt_in.shape[0]
    r_tok = vt_tok.shape[0]
    n_sc = len(scored_col_idx)

    src_z = np.zeros((n_rows, 6, r_in), dtype=np.float32)
    src_sk = np.zeros((n_rows, 6, n_sc), dtype=np.float32)
    src_w = np.zeros((n_rows, 6), dtype=np.float32)
    src_rel = np.zeros((n_rows, 6), dtype=np.float32)
    src_str = np.zeros((n_rows, 6), dtype=np.float32)
    src_tok = np.zeros((n_rows, 6, r_tok + 4), dtype=np.float32)
    src_mask = np.zeros((n_rows, 6), dtype=np.float32)
    src_ridx = np.zeros((n_rows, 6), dtype=np.int64)

    line_oh = np.zeros((n_rows, 6), dtype=np.float32)
    base3 = np.zeros((n_rows, 3), dtype=np.float32)
    tg_feat = np.zeros((n_rows, tg_emb.shape[1]), dtype=np.float32)
    u_lm = np.zeros((n_rows, n_sc), dtype=np.float32)

    xm_flat = x_mean.ravel()
    lines = meta_df["line"].to_numpy()
    genes = meta_df["target_gene"].to_numpy()

    for i in range(n_rows):
        t_line, gene = str(lines[i]), str(genes[i])
        line_oh[i, a2i[t_line]] = 1.0
        u_lm[i] = u_lm_500[t_line]
        g_col = gene_to_col.get(gene)
        if g_col is not None:
            tg_feat[i] = tg_emb[g_col]
            tb = float(baseline_log[t_line][g_col])
            all_b = float(np.mean(b_mat[g_col]))
            base3[i] = [tb, tb - all_b, 1.0]

        recs = by_gene.get(gene)
        if not recs:
            continue
        for s_line, (r_idx, nc) in recs.items():
            if s_line == t_line:
                continue
            s_idx = a2i[s_line]
            rel = float(nc) / (float(nc) + 30.0)
            w = rel * (0.65 if s_line in EXTRA_LINES else 1.0)
            v_norm = x_imp[r_idx] / line_rms[s_line]
            v_rms = float(np.sqrt(np.mean(v_norm * v_norm)))
            v_c = v_norm - float(np.mean(v_norm))
            v_std = max(float(np.sqrt(np.mean(v_c * v_c))), 1e-6)
            v_unit = v_c / max(float(np.linalg.norm(v_c)), 1e-8)

            src_z[i, s_idx] = ((v_norm - xm_flat) @ vt_in.T).astype(np.float32)
            src_sk[i, s_idx] = v_norm[scored_col_idx].astype(np.float32)
            src_w[i, s_idx] = w
            src_rel[i, s_idx] = rel
            src_str[i, s_idx] = float(np.log1p(v_rms))
            src_mask[i, s_idx] = 1.0
            src_ridx[i, s_idx] = int(r_idx)

            tok_96 = ((v_c / (v_std + 0.5)) @ vt_tok.T).astype(np.float32)
            src_tok[i, s_idx, :r_tok] = tok_96
            src_tok[i, s_idx, r_tok] = rel
            src_tok[i, s_idx, r_tok + 1] = float(np.log1p(v_rms))
            src_tok[i, s_idx, r_tok + 2] = float(np.dot(v_unit, u_lm_6546[s_line]))
            src_tok[i, s_idx, r_tok + 3] = float(np.dot(v_unit, line_mean_unit[t_line]))

    return (
        src_z,
        src_sk,
        src_w,
        src_rel,
        src_str,
        src_tok,
        src_mask,
        src_ridx,
        line_oh,
        base3,
        tg_feat,
        u_lm,
    )


def pool_y0_prior(
    ridge_per_src: torch.Tensor,
    src_sk: torch.Tensor,
    static_w: torch.Tensor,
    line_mask: torch.Tensor,
) -> torch.Tensor:
    w_eff = static_w * line_mask
    r_valid = (ridge_per_src.abs().sum(dim=-1) > 1e-5).to(w_eff.dtype) * w_eff
    r_den = r_valid.sum(dim=1, keepdim=True)
    r_pool = (r_valid.unsqueeze(-1) * ridge_per_src).sum(dim=1) / r_den.clamp(min=1e-8)
    sk_pool = (w_eff.unsqueeze(-1) * src_sk).sum(dim=1) / w_eff.sum(dim=1, keepdim=True).clamp(
        min=1e-8
    )
    has_r = (r_den > 1e-5).to(r_pool.dtype)
    return has_r * row_zscore_torch(r_pool) + (1.0 - has_r) * row_zscore_torch(sk_pool)


def sample_sc_svd_jackknife(
    net: SelfCondFlowBridgeSVD,
    pack_t: list[torch.Tensor],
    ridge_t: torch.Tensor,
    agg_svd_fn,
    n_steps: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_1step_tta, p_3step_tta) with Jackknife Leave-One-Source-Out TTA."""
    net.eval()

    def rollout(slc: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            xb, cd, tk, lm = agg_svd_fn(slc)
            y0 = pool_y0_prior(ridge_t, slc[1], slc[2], lm)
            ctx = net.encode_context(tk, lm, slc[10], cd)
            y_cur = y0
            y_self = torch.zeros_like(y0)
            p_1s = None
            for step in range(n_steps):
                t_val = torch.full(
                    (y_cur.shape[0], 1),
                    step / float(n_steps),
                    device=y_cur.device,
                    dtype=y_cur.dtype,
                )
                y1_hat = row_zscore_torch(
                    net.denoise_from_ctx(y_cur, y_self, t_val, y0, xb, ctx, cd, slc[11])[0]
                )
                if step == 0:
                    p_1s = y1_hat
                y_self = y1_hat
                y_cur = y_cur + (y1_hat - y_cur) / float(n_steps - step)
            assert p_1s is not None
            return (
                row_zscore_np(p_1s.cpu().numpy().astype(np.float64)),
                row_zscore_np(y_cur.cpu().numpy().astype(np.float64)),
            )

    p1_f, p3_f = rollout(pack_t)
    sm_orig = pack_t[6]
    n_src_t = sm_orig.sum(dim=1)
    n_src_np = n_src_t.cpu().numpy()
    s1_sum, s3_sum = 2.0 * p1_f, 2.0 * p3_f
    w_sum = np.full((len(p1_f), 1), 2.0, dtype=np.float64)
    for s_drop in range(6):
        has_s_t = (sm_orig[:, s_drop] > 0.5) & (n_src_t >= 2.0)
        if not bool(has_s_t.any().item()):
            continue
        sm_d = sm_orig.clone()
        sm_d[has_s_t, s_drop] = 0.0
        slc = [sm_d if i == 6 else t for i, t in enumerate(pack_t)]
        p1_d, p3_d = rollout(slc)
        w_d = np.where(has_s_t.cpu().numpy(), 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
        s1_sum += w_d * p1_d
        s3_sum += w_d * p3_d
        w_sum += w_d
    return row_zscore_np(s1_sum / w_sum), row_zscore_np(s3_sum / w_sum)


def sample_sc_raw_jackknife(
    net: SelfCondFlowBridgeRaw6546,
    pack_t: list[torch.Tensor],
    ridge_t: torch.Tensor,
    t_x_src: torch.Tensor,
    t_xm: torch.Tensor,
    t_raw_std: torch.Tensor,
    agg_svd_fn,
    n_steps: int = 3,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    n_rows = pack_t[0].shape[0]

    def rollout_all(slc: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        p1_l, p3_l = [], []
        with torch.no_grad():
            for cs in range(0, n_rows, chunk_size):
                ce = min(cs + chunk_size, n_rows)
                sub = [t[cs:ce] for t in slc]
                _, cd, tk, lm = agg_svd_fn(sub)
                y0 = pool_y0_prior(ridge_t[cs:ce], sub[1], sub[2], lm)
                h_raw, ctx = net.encode_raw_and_ctx(
                    tk, lm, sub[2], t_x_src[sub[7]], sub[10], cd, t_xm, t_raw_std
                )
                y_cur = y0
                y_self = torch.zeros_like(y0)
                p_1s = None
                for step in range(n_steps):
                    t_val = torch.full(
                        (y_cur.shape[0], 1),
                        step / float(n_steps),
                        device=y_cur.device,
                        dtype=y_cur.dtype,
                    )
                    y1_hat = row_zscore_torch(
                        net.denoise_from_enc(
                            y_cur, y_self, t_val, y0, h_raw, sub[10], ctx, cd, sub[11]
                        )[0]
                    )
                    if step == 0:
                        p_1s = y1_hat
                    y_self = y1_hat
                    y_cur = y_cur + (y1_hat - y_cur) / float(n_steps - step)
                assert p_1s is not None
                p1_l.append(p_1s.cpu().numpy().astype(np.float64))
                p3_l.append(y_cur.cpu().numpy().astype(np.float64))
        return row_zscore_np(np.vstack(p1_l)), row_zscore_np(np.vstack(p3_l))

    p1_f, p3_f = rollout_all(pack_t)
    sm_orig = pack_t[6]
    n_src_t = sm_orig.sum(dim=1)
    n_src_np = n_src_t.cpu().numpy()
    s1_sum, s3_sum = 2.0 * p1_f, 2.0 * p3_f
    w_sum = np.full((n_rows, 1), 2.0, dtype=np.float64)
    for s_drop in range(6):
        has_s_t = (sm_orig[:, s_drop] > 0.5) & (n_src_t >= 2.0)
        if not bool(has_s_t.any().item()):
            continue
        sm_d = sm_orig.clone()
        sm_d[has_s_t, s_drop] = 0.0
        slc = [sm_d if i == 6 else t for i, t in enumerate(pack_t)]
        p1_d, p3_d = rollout_all(slc)
        w_d = np.where(has_s_t.cpu().numpy(), 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
        s1_sum += w_d * p1_d
        s3_sum += w_d * p3_d
        w_sum += w_d
    return row_zscore_np(s1_sum / w_sum), row_zscore_np(s3_sum / w_sum)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Steps 24-25 SelfCond FlowBridge GPU Trainer | device={device} ===", flush=True)

    data_dir = find_data_dir()
    print("Data dir:", data_dir, flush=True)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=0)
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    gene_cols = [c for c in train_df.columns if c not in set(META_COLS)]
    gene_to_col = {g: i for i, g in enumerate(gene_cols)}
    scored_col_idx = np.array([gene_to_col[g] for g in scored_genes], dtype=np.int64)
    scored_gene_to_idx = {g: i for i, g in enumerate(scored_genes)}

    meta_df = train_df[list(META_COLS)].copy()
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32, copy=True)

    b_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")[gene_cols]
    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")[gene_cols]
    line_mean_unit, u_lm_6546, u_lm_500 = {}, {}, {}
    for ln in lm_df.index:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)
        vc = v - float(np.mean(v))
        u_lm_6546[str(ln)] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx] - float(np.mean(v[scored_col_idx]))
        u_lm_500[str(ln)] = v5 / max(float(np.linalg.norm(v5)), 1e-8)

    n_splits = 10
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=42)
    query_cols = ["line", "target_gene"]
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    val_idx_list, fold_id_list, k_scored_list = [], [], []
    oof_n1_list, var_n1_list = [], []
    oof_n3_list, var_n3_list = [], []
    oof_o3_list, var_o3_list = [], []
    te_n1_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
    te_n3_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
    te_o3_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        by_gene: dict[str, dict[str, tuple[int, float]]] = {}
        line_rows: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
        for r_i, (ln, g, nc) in enumerate(
            zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])
        ):
            s_ln, s_g = str(ln), str(g)
            line_rows[s_ln].append(r_i)
            by_gene.setdefault(s_g, {})[s_ln] = (r_i, float(nc))

        x_imp = np.where(np.isnan(x_tr), 0.0, x_tr).astype(np.float64)
        for ln, rows in line_rows.items():
            if not rows:
                continue
            sub = x_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                x_imp[rows] = np.where(nan_m, col_m[None, :], sub)

        line_rms = {
            ln: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
            for ln, rows in line_rows.items()
            if rows
        }
        x_src_norm = np.zeros_like(x_imp, dtype=np.float32)
        for ln, rows in line_rows.items():
            if rows:
                x_src_norm[rows] = (x_imp[rows] / line_rms[ln]).astype(np.float32)

        tg_emb, b_mat, vt_tok = fit_tg_and_tok_basis(
            x_imp, line_rows, baseline_log, tg_rank=64, tok_rank=96, seed=42
        )
        xa_tr_all, has_tr = build_raw_agg(meta_tr, by_gene, x_imp, line_rms)
        meta_use = meta_tr.loc[has_tr].reset_index(drop=True)
        xa_u = xa_tr_all[has_tr]
        xm = np.mean(xa_u, axis=0, keepdims=True)
        xc = xa_u - xm
        u_in, s_in, vt_in = randomized_svd(xc, n_components=160, random_state=42)
        z_tr_ref = u_in * s_in[None, :]
        z_std = np.maximum(np.std(z_tr_ref, axis=0, keepdims=True), 1e-6)
        sk_std = np.maximum(np.std(xa_u[:, scored_col_idx], axis=0, keepdims=True), 1e-6)
        raw_std = np.maximum(np.std(xc, axis=0, keepdims=True), 1e-6)

        tr_pack = build_per_source_pack(
            meta_use, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        va_pack = build_per_source_pack(
            meta_va, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        te_pack = build_per_source_pack(
            test_df[query_cols], by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        tr_ridge, va_ridge, te_ridge = build_per_source_loo_ridge(
            meta_use, meta_va, test_df[query_cols], x_tr, x_imp, by_gene,
            scored_col_idx, scored_genes,
        )

        tk_std = np.maximum(tr_pack[5].std(axis=(0, 1), keepdims=True), 1e-6)
        tr_t = [torch.from_numpy(a).to(device) for a in tr_pack]
        va_t = [torch.from_numpy(a).to(device) for a in va_pack]
        te_t = [torch.from_numpy(a).to(device) for a in te_pack]
        t_tk_std = torch.from_numpy(tk_std.astype(np.float32)).to(device)
        tr_t[5] = tr_t[5] / t_tk_std
        va_t[5] = va_t[5] / t_tk_std
        te_t[5] = te_t[5] / t_tk_std

        t_tr_ridge = torch.from_numpy(tr_ridge).to(device)
        t_va_ridge = torch.from_numpy(va_ridge).to(device)
        t_te_ridge = torch.from_numpy(te_ridge).to(device)
        t_z_std = torch.from_numpy(z_std.astype(np.float32)).to(device)
        t_sk_std = torch.from_numpy(sk_std.astype(np.float32)).to(device)
        t_xm = torch.from_numpy(xm.astype(np.float32)).to(device)
        t_raw_std = torch.from_numpy(raw_std.astype(np.float32)).to(device)
        t_x_src = torch.from_numpy(x_src_norm).to(device)

        def agg_svd(pack_slice):
            sz, ssk, sw, srel, sst, stk, sm, _, loh, b3, tg, _ = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            z_a = (w_eff.unsqueeze(-1) * sz).sum(dim=1) / den / t_z_std
            sk_a = (w_eff.unsqueeze(-1) * ssk).sum(dim=1) / den / t_sk_std
            cd = torch.cat([loh, srel * sm, sst * sm, b3], dim=1)
            xb = torch.cat([z_a, sk_a, tg, cd], dim=1)
            return xb, cd, stk * sm.unsqueeze(-1), sm

        y_raw = x_tr[has_tr][:, scored_col_idx].astype(np.float64)
        lines_use = meta_use["line"].to_numpy()
        y_all_tr = x_imp[has_tr]
        y_all_norm = np.zeros_like(y_all_tr)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_all_norm[ml] = soft_row_norm(y_all_tr[ml], 0.5)
        u_y, s_y, _ = randomized_svd(
            y_all_norm - y_all_norm.mean(axis=0, keepdims=True), n_components=256, random_state=42
        )
        yaux_tr = (u_y * s_y[None, :]).astype(np.float32)
        yaux_tr = yaux_tr / np.maximum(np.std(yaux_tr, axis=0, keepdims=True), 1e-6)

        y_norm = np.zeros_like(y_raw)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml] = soft_row_norm(y_raw[ml], 0.5)
        mask_arr = (~np.isnan(y_raw)).astype(np.float32)
        for ri, tg in enumerate(meta_use["target_gene"]):
            si = scored_gene_to_idx.get(str(tg))
            if si is not None:
                mask_arr[ri, si] = 0.0
        yt_f32 = np.nan_to_num(y_raw, nan=0.0).astype(np.float32)
        yn_f32 = y_norm.astype(np.float32)
        y_z_clean = row_zscore_np(np.nan_to_num(y_raw, nan=0.0)).astype(np.float32)

        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        rel_w = nc / (nc + 30.0)
        sw_f32 = np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35 * rel_w, rel_w)

        t_yt = torch.from_numpy(yt_f32).to(device)
        t_yn = torch.from_numpy(yn_f32).to(device)
        t_yz = torch.from_numpy(y_z_clean).to(device)
        t_m = torch.from_numpy(mask_arr).to(device)
        t_w = torch.from_numpy(sw_f32.astype(np.float32)).to(device)
        t_ya = torch.from_numpy(yaux_tr).to(device)

        line_ids = np.array([a2i[str(ln)] for ln in lines_use], dtype=np.int64)
        emb_knn = np.hstack([z_tr_ref / z_std, tr_pack[10][:, :64]])
        emb_knn /= np.maximum(np.linalg.norm(emb_knn, axis=1, keepdims=True), 1e-8)
        knn_idx = np.zeros((len(meta_use), 20), dtype=np.int64)
        for lv in range(6):
            pos = np.where(line_ids == lv)[0]
            if len(pos) <= 21:
                continue
            sim = emb_knn[pos] @ emb_knn[pos].T
            np.fill_diagonal(sim, -2.0)
            knn_idx[pos] = pos[np.argpartition(-sim, kth=20, axis=1)[:, :20]]

        n_rows = len(meta_use)
        batch_size = 256

        # --- Model N (Step 24a & 24b): Self-Conditioned FlowBridge-SVD (8 seeds x 165 ep) ---
        va_n1_seeds, va_n3_seeds, te_n1_seeds, te_n3_seeds = [], [], [], []
        ep_svd = 165
        for s_idx in range(8):
            seed = 10042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            net = SelfCondFlowBridgeSVD(
                line_feat_dim=100,
                base_in_dim=160 + len(scored_genes) + 71 + 21,
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            swa_net = copy.deepcopy(net)
            swa_n = 0
            opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=0.10)

            for ep in range(1, ep_svd + 1):
                if ep <= 130:
                    lr_cur = 0.35e-3 + 0.5 * (1.8e-3 - 0.35e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 130.0)
                    )
                else:
                    lr_cur = 0.35e-3
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                net.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xb, cdb, tkb, lmb = agg_svd(slc)
                    y0 = pool_y0_prior(t_tr_ridge[idx], slc[1], slc[2], lmb)
                    tgb, ub = slc[10], slc[11]
                    ytb, ynb, yzb, mb, wb, yab = (
                        t_yt[idx], t_yn[idx], t_yz[idx], t_m[idx], t_w[idx], t_ya[idx]
                    )

                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xb2, cdb2, tkb2, lmb2 = agg_svd(slc2)
                        y0_2 = pool_y0_prior(t_tr_ridge[j_g], slc2[1], slc2[2], lmb2)
                        xb = lam * xb + (1.0 - lam) * xb2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        y0 = row_zscore_torch(lam * y0 + (1.0 - lam) * y0_2)
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        yzb = row_zscore_torch(lam * yzb + (1.0 - lam) * t_yz[j_g])
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]

                    xb = xb + 0.10 * torch.randn_like(xb)
                    bsz = xb.shape[0]
                    # 30% exact t=0 (1-step calibration), 70% continuous t in (0, 1)
                    t_b = torch.rand((bsz, 1), device=device)
                    t_b = torch.where(
                        torch.rand((bsz, 1), device=device) < 0.30, torch.zeros_like(t_b), t_b
                    )
                    ctx = net.encode_context(tkb, lmb, tgb, cdb)

                    # Self-conditioning on 50% of batches (eliminates multi-step exposure bias!)
                    if rng.random() < 0.50:
                        with torch.no_grad():
                            y_self = row_zscore_torch(
                                net.denoise_from_ctx(
                                    y0,
                                    torch.zeros_like(y0),
                                    torch.zeros_like(t_b),
                                    y0,
                                    xb,
                                    ctx.detach(),
                                    cdb,
                                    ub,
                                )[0]
                            )
                        # Blend bridge endpoint 50/50 between own draft & target to match ODE!
                        y1_safe = mb * yzb + (1.0 - mb) * y0
                        y_end = 0.5 * y_self + 0.5 * y1_safe
                    else:
                        y_self = torch.zeros_like(y0)
                        y_end = mb * yzb + (1.0 - mb) * y0

                    bridge_std = 0.25 * torch.sqrt((t_b * (1.0 - t_b)).clamp(min=0.0)) + 0.06
                    y_t = (1.0 - t_b) * y0 + t_b * y_end + bridge_std * torch.randn_like(y0)

                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net.denoise_from_ctx(y_t, y_self, t_b, y0, xb, ctx, cdb, ub)
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.12
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()

                if ep >= 130:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            p1_va, p3_va = sample_sc_svd_jackknife(swa_net, va_t, t_va_ridge, agg_svd, n_steps=3)
            p1_te, p3_te = sample_sc_svd_jackknife(swa_net, te_t, t_te_ridge, agg_svd, n_steps=3)
            va_n1_seeds.append(p1_va)
            va_n3_seeds.append(p3_va)
            te_n1_seeds.append(p1_te)
            te_n3_seeds.append(p3_te)

        va_n1_stack = np.stack(va_n1_seeds, axis=0)
        va_n1 = np.mean(va_n1_stack, axis=0)
        var_n1 = np.mean(np.var(va_n1_stack, axis=0), axis=1)
        te_n1_accum += np.mean(np.stack(te_n1_seeds, axis=0), axis=0) / n_splits

        va_n3_stack = np.stack(va_n3_seeds, axis=0)
        va_n3 = np.mean(va_n3_stack, axis=0)
        var_n3 = np.mean(np.var(va_n3_stack, axis=0), axis=1)
        te_n3_accum += np.mean(np.stack(te_n3_seeds, axis=0), axis=0) / n_splits

        # --- Model O (Step 25): Self-Conditioned FlowBridge-Raw6546 (6 seeds x 160 ep) ---
        va_o1_seeds, va_o3_seeds, te_o3_seeds = [], [], []
        ep_raw = 160
        for s_idx in range(6):
            seed = 11042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            net_o = SelfCondFlowBridgeRaw6546(
                line_feat_dim=100,
                raw_dim=len(gene_cols),
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            swa_o = copy.deepcopy(net_o)
            swa_no = 0
            opt_o = torch.optim.AdamW(net_o.parameters(), lr=1.5e-3, weight_decay=0.10)

            for ep in range(1, ep_raw + 1):
                if ep <= 130:
                    lr_cur = 0.30e-3 + 0.5 * (1.5e-3 - 0.30e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 130.0)
                    )
                else:
                    lr_cur = 0.30e-3
                for pg in opt_o.param_groups:
                    pg["lr"] = lr_cur

                net_o.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    _, cdb, tkb, lmb = agg_svd(slc)
                    raw_ps = t_x_src[slc[7]]
                    swb, tgb, ub = slc[2], slc[10], slc[11]
                    y0 = pool_y0_prior(t_tr_ridge[idx], slc[1], swb, lmb)
                    ytb, ynb, yzb, mb, wb, yab = (
                        t_yt[idx], t_yn[idx], t_yz[idx], t_m[idx], t_w[idx], t_ya[idx]
                    )

                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        _, cdb2, tkb2, lmb2 = agg_svd(slc2)
                        raw_ps2 = t_x_src[slc2[7]]
                        y0_2 = pool_y0_prior(t_tr_ridge[j_g], slc2[1], slc2[2], lmb2)
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        swb = lam * swb + (1.0 - lam) * slc2[2]
                        raw_ps = lam * raw_ps + (1.0 - lam) * raw_ps2
                        y0 = row_zscore_torch(lam * y0 + (1.0 - lam) * y0_2)
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        yzb = row_zscore_torch(lam * yzb + (1.0 - lam) * t_yz[j_g])
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]

                    bsz = cdb.shape[0]
                    t_b = torch.rand((bsz, 1), device=device)
                    t_b = torch.where(
                        torch.rand((bsz, 1), device=device) < 0.30, torch.zeros_like(t_b), t_b
                    )
                    h_raw, ctx = net_o.encode_raw_and_ctx(
                        tkb, lmb, swb, raw_ps, tgb, cdb, t_xm, t_raw_std
                    )
                    if rng.random() < 0.50:
                        with torch.no_grad():
                            y_self = row_zscore_torch(
                                net_o.denoise_from_enc(
                                    y0,
                                    torch.zeros_like(y0),
                                    torch.zeros_like(t_b),
                                    y0,
                                    h_raw.detach(),
                                    tgb,
                                    ctx.detach(),
                                    cdb,
                                    ub,
                                )[0]
                            )
                        y1_safe = mb * yzb + (1.0 - mb) * y0
                        y_end = 0.5 * y_self + 0.5 * y1_safe
                    else:
                        y_self = torch.zeros_like(y0)
                        y_end = mb * yzb + (1.0 - mb) * y0

                    bridge_std = 0.25 * torch.sqrt((t_b * (1.0 - t_b)).clamp(min=0.0)) + 0.06
                    y_t = (1.0 - t_b) * y0 + t_b * y_end + bridge_std * torch.randn_like(y0)

                    opt_o.zero_grad(set_to_none=True)
                    out_sc, out_aux = net_o.denoise_from_enc(
                        y_t, y_self, t_b, y0, h_raw, tgb, ctx, cdb, ub
                    )
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.12
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net_o.parameters(), 2.0)
                    opt_o.step()

                if ep >= 130:
                    with torch.no_grad():
                        if swa_no == 0:
                            for ps, p in zip(swa_o.parameters(), net_o.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_o.parameters(), net_o.parameters()):
                                ps.mul_(swa_no / (swa_no + 1.0)).add_(p, alpha=1.0 / (swa_no + 1.0))
                        swa_no += 1

            po1_va, po3_va = sample_sc_raw_jackknife(
                swa_o, va_t, t_va_ridge, t_x_src, t_xm, t_raw_std, agg_svd, n_steps=3
            )
            _, po3_te = sample_sc_raw_jackknife(
                swa_o, te_t, t_te_ridge, t_x_src, t_xm, t_raw_std, agg_svd, n_steps=3
            )
            va_o1_seeds.append(po1_va)
            va_o3_seeds.append(po3_va)
            te_o3_seeds.append(po3_te)

        va_o3_stack = np.stack(va_o3_seeds, axis=0)
        va_o3 = np.mean(va_o3_stack, axis=0)
        var_o3 = np.mean(np.var(va_o3_stack, axis=0), axis=1)
        te_o3_accum += np.mean(np.stack(te_o3_seeds, axis=0), axis=0) / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_n1, _ = score_pearson(y_va_true, va_n1, tg_va, scored_genes)
        sc_n3, _ = score_pearson(y_va_true, va_n3, tg_va, scored_genes)
        sc_o1, _ = score_pearson(y_va_true, np.mean(va_o1_seeds, axis=0), tg_va, scored_genes)
        sc_o3, _ = score_pearson(y_va_true, va_o3, tg_va, scored_genes)
        sc_no, _ = score_pearson(y_va_true, 0.55 * va_n3 + 0.45 * va_o3, tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_n1_list.append(va_n1)
        var_n1_list.append(var_n1)
        oof_n3_list.append(va_n3)
        var_n3_list.append(var_n3)
        oof_o3_list.append(va_o3)
        var_o3_list.append(var_o3)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"SCFlow-SVD(1s={sc_n1:.5f}, 3s={sc_n3:.5f}) | "
            f"SCFlow-Raw(1s={sc_o1:.5f}, 3s={sc_o3:.5f}) | 55/45={sc_no:.5f}",
            flush=True,
        )

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_n1 = np.vstack(oof_n1_list)[order]
    var_n1 = np.concatenate(var_n1_list)[order]
    oof_n3 = np.vstack(oof_n3_list)[order]
    var_n3 = np.concatenate(var_n3_list)[order]
    oof_o3 = np.vstack(oof_o3_list)[order]
    var_o3 = np.concatenate(var_o3_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    tg_oof = meta_oof["target_gene"].tolist()

    sc_n1_all, pe_n1 = score_pearson(y_oof_true, oof_n1, tg_oof, scored_genes)
    sc_n3_all, pe_n3 = score_pearson(y_oof_true, oof_n3, tg_oof, scored_genes)
    sc_o3_all, pe_o3 = score_pearson(y_oof_true, oof_o3, tg_oof, scored_genes)
    sc_no_all, _ = score_pearson(y_oof_true, 0.55 * oof_n3 + 0.45 * oof_o3, tg_oof, scored_genes)
    pl_n1 = {ln: float(np.mean(pe_n1[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES}
    pl_n3 = {ln: float(np.mean(pe_n3[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES}
    pl_o3 = {ln: float(np.mean(pe_o3[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES}

    print(f"\n=== Steps 24-25 SelfCond FlowBridge Complete ({time.time() - t0:.1f}s) ===")
    print(f"Step 24a (SCFlow-SVD 1-step + TTA, 80 nets): {sc_n1_all:.5f} | {pl_n1}")
    print(f"Step 24b (SCFlow-SVD 3-step + TTA, 80 nets): {sc_n3_all:.5f} | {pl_n3}")
    print(f"Step 25  (SCFlow-Raw 3-step + TTA, 60 nets): {sc_o3_all:.5f} | {pl_o3}")
    print(f"55/45 Blend (24b + 25):                      {sc_no_all:.5f}")

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    for tag, oof_m, var_m in [
        ("step24a_gpu_sc_flow_1step_source_only_cross_line_10fold.npz", oof_n1, var_n1),
        ("step24b_gpu_sc_flow_3step_source_only_cross_line_10fold.npz", oof_n3, var_n3),
        ("step25_gpu_sc_flow_raw6546_source_only_cross_line_10fold.npz", oof_o3, var_o3),
    ]:
        np.savez_compressed(
            out_dir / tag,
            val_idx=all_val_idx,
            preds=oof_m.astype(np.float32),
            pred_var=var_m.astype(np.float32),
            fold_ids=all_fold_ids,
            k_scored=all_k_scored,
        )
    (out_dir / "metrics_gpu_sc_flow_bridge.json").write_text(
        json.dumps(
            {
                "step24a_sc_flow_1step": {"mean_pearson": sc_n1_all, "per_line": pl_n1},
                "step24b_sc_flow_3step": {"mean_pearson": sc_n3_all, "per_line": pl_n3},
                "step25_sc_flow_raw6546": {"mean_pearson": sc_o3_all, "per_line": pl_o3},
                "blend_55_45": sc_no_all,
            },
            indent=2,
        )
    )
    for fname, te_mat in [
        ("SUB-036_step24a_gpu_sc_flow_1step.csv", te_n1_accum),
        ("SUB-037_step24b_gpu_sc_flow_3step.csv", te_n3_accum),
        ("SUB-038_step25_gpu_sc_flow_raw6546.csv", te_o3_accum),
    ]:
        sub_df = pd.concat(
            [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_mat, columns=scored_genes)],
            axis=1,
        )
        sub_df.to_csv(out_dir / fname, index=False)
        print(f"Saved {out_dir / fname} ({sub_df.shape})")


if __name__ == "__main__":
    main()

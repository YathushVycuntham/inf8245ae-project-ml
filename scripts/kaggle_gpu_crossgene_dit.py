"""Kaggle / Colab GPU Trainer — Step 32: CrossGeneDiT (500-Gene Cross-Gene Diffusion Transformer).

Upgrades Step 22 FlowBridge (which gave +0.00061 Stage-2 stack lift) with a true 500-gene
Diffusion Transformer (AdaLN-Zero DiT) conditioned on exact-LOO Pairwise Ridge (t=0 anchor),
all 6 per-source Ridge & raw gene responses, in-fold gene co-expression SVD embeddings,
6-line Cross-Attention perturbation context, and BioAug + SWA + 6-step Heun ODE + Jackknife TTA.

Strictly uses competition training data only (zero external data/embeddings) and matches
``knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)`` bit-for-bit, with the
``by_gene_full`` test-time source lookup fix and exact WLS ``n_cells / (n_cells + 30)`` weights.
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
from torch.nn import functional as F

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
    raise FileNotFoundError("Could not locate test.csv under /kaggle/input, data/raw, or /content/data.")


def make_cross_line_folds(meta_df: pd.DataFrame, n_splits: int = 10, seed: int = 42) -> np.ndarray:
    folds = np.full(len(meta_df), -1, dtype=np.int64)
    scored_mask = ~meta_df["extra_line"].to_numpy(dtype=bool)
    scored_meta = meta_df.loc[scored_mask]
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


def masked_pearson_mse_loss(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    y_norm: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
    mse_weight: float = 0.12,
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
    best_loo = np.zeros_like(y_tgt)
    best_dual_w = np.zeros_like(yw)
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
    src_mask: torch.Tensor, p_row: float = 0.50, p_drop: float = 0.35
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


class AdaLNZeroDiTBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN across 500 gene tokens with AdaLN-Zero conditioning."""

    def __init__(self, d_model: int = 96, n_heads: int = 4, cond_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.ada_lin = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * d_model))
        nn.init.zeros_(self.ada_lin[-1].weight)
        nn.init.zeros_(self.ada_lin[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        bsz, seq, d = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_lin(c).unsqueeze(1).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1) + shift1
        qkv = self.qkv(h).view(bsz, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, d)
        x = x + gate1 * self.drop(self.proj(attn))

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.ffn(h2)
        return x


class CrossGeneDiT(nn.Module):
    """500-Gene Cross-Gene Diffusion Transformer (Rectified Flow Bridge from Exact-LOO Ridge)."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        base_cond_dim: int,
        gene_svd_dim: int = 24,
        n_scored: int = 500,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.16,
    ) -> None:
        super().__init__()
        self.n_scored = n_scored
        self.d_attn = 64
        self.n_attn_heads = 4
        self.d_attn_head = self.d_attn // self.n_attn_heads

        # 6-Line Cross-Attention for global perturbation context & Ridge anchor pooling
        self.k_proj = nn.Linear(tok_dim, self.d_attn)
        self.v_proj = nn.Linear(tok_dim, self.d_attn)
        self.q_proj = nn.Linear(base_cond_dim + tg_dim, self.d_attn)
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, self.d_attn) * 0.02)
        self.attn_norm = nn.LayerNorm(self.d_attn)

        self.time_emb = SinusoidalTimeEmb(32)
        cond_in = 32 + self.d_attn + tg_dim + base_cond_dim
        self.cond_dim = 128
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_in, self.cond_dim),
            nn.LayerNorm(self.cond_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.cond_dim, self.cond_dim),
        )

        # Per-gene token encoder: [x_t(1), x_0(1), src_ridge(6), src_raw(6), src_mask(6),
        #                          base_tgt(1), base_diff(1), u_lm(1), is_self(1), gene_svd(24), gene_emb(16)]
        self.gene_emb = nn.Embedding(n_scored, 16)
        gene_in_dim = 1 + 1 + 6 + 6 + 6 + 1 + 1 + 1 + 1 + gene_svd_dim + 16
        self.token_in = nn.Sequential(
            nn.Linear(gene_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [AdaLNZeroDiTBlock(d_model, n_heads, self.cond_dim, dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.token_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.token_head.weight)
        nn.init.zeros_(self.token_head.bias)

        # Explicit 1D u_lm PC1 subspace head
        self.c_head = nn.Sequential(
            nn.Linear(d_model + self.cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)

    def encode_context_and_anchor(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = src_tok.shape[0]
        k = (self.k_proj(src_tok) + self.src_id_emb).view(bsz, 6, self.n_attn_heads, self.d_attn_head)
        v = self.v_proj(src_tok).view(bsz, 6, self.n_attn_heads, self.d_attn_head)
        q = self.q_proj(torch.cat([base_cond, tg_feat], dim=-1)).view(bsz, 1, self.n_attn_heads, self.d_attn_head)
        logits = (q * k).sum(dim=-1) / (self.d_attn_head**0.5)
        m2d = src_mask.unsqueeze(-1)
        logits = logits.masked_fill(m2d < 0.5, -1e9)
        attn = torch.softmax(logits, dim=1) * m2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ctx = self.attn_norm((attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn))

        w_stat = src_w * src_mask
        w_stat = w_stat / w_stat.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_pool = 0.5 * w_stat + 0.5 * attn.mean(dim=-1)
        x0 = row_zscore_torch((w_pool.unsqueeze(-1) * src_ridge).sum(dim=1))
        return ctx, x0

    def denoise_x1(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x0: torch.Tensor,
        ctx: torch.Tensor,
        src_ridge: torch.Tensor,
        src_raw: torch.Tensor,
        src_mask: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        base_tgt_g: torch.Tensor,
        base_diff_g: torch.Tensor,
        u_lm: torch.Tensor,
        is_self: torch.Tensor,
        gene_svd: torch.Tensor,
    ) -> torch.Tensor:
        bsz, g_n = x_t.shape
        c_glob = self.cond_mlp(torch.cat([self.time_emb(t), ctx, tg_feat, base_cond], dim=-1))

        g_ids = torch.arange(g_n, device=x_t.device).unsqueeze(0).expand(bsz, g_n)
        ge = self.gene_emb(g_ids)
        g_svd = gene_svd.unsqueeze(0).expand(bsz, g_n, -1)
        m_exp = src_mask.unsqueeze(1).expand(bsz, g_n, 6)
        r_tok = (src_ridge * src_mask.unsqueeze(-1)).transpose(1, 2)  # (B, 500, 6)
        raw_tok = (src_raw * src_mask.unsqueeze(-1)).transpose(1, 2)  # (B, 500, 6)

        tok_in = torch.cat(
            [
                x_t.unsqueeze(-1),
                x0.unsqueeze(-1),
                r_tok,
                raw_tok,
                m_exp,
                base_tgt_g.unsqueeze(-1),
                base_diff_g.unsqueeze(-1),
                u_lm.unsqueeze(-1),
                is_self.unsqueeze(-1),
                g_svd,
                ge,
            ],
            dim=-1,
        )
        h = self.token_in(tok_in)
        for blk in self.blocks:
            h = blk(h, c_glob)
        h = self.norm_out(h)
        delta = self.token_head(h).squeeze(-1)
        c_shift = self.c_head(torch.cat([h.mean(dim=1), c_glob], dim=-1))
        return x0 + delta + c_shift * u_lm

    @torch.no_grad()
    def sample_heun_ode(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        src_raw: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        base_tgt_g: torch.Tensor,
        base_diff_g: torch.Tensor,
        u_lm: torch.Tensor,
        is_self: torch.Tensor,
        gene_svd: torch.Tensor,
        n_steps: int = 6,
    ) -> torch.Tensor:
        """2nd-order Heun deterministic Rectified Flow ODE sampler from x0 (t=0) to x1 (t=1)."""
        ctx, x0 = self.encode_context_and_anchor(src_tok, src_mask, src_w, src_ridge, tg_feat, base_cond)
        bsz = x0.shape[0]
        x = x0.clone()
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t_cur = step * dt
            t_vec = torch.full((bsz,), t_cur, device=x.device, dtype=x.dtype)
            x1_hat = self.denoise_x1(
                x, t_vec, x0, ctx, src_ridge, src_raw, src_mask, tg_feat, base_cond,
                base_tgt_g, base_diff_g, u_lm, is_self, gene_svd,
            )
            v1 = (x1_hat - x) / max(1.0 - t_cur, 1e-3)
            if step == n_steps - 1:
                x = x1_hat
            else:
                x_euler = x + dt * v1
                t_next = (step + 1) * dt
                t_vec2 = torch.full((bsz,), t_next, device=x.device, dtype=x.dtype)
                x1_hat2 = self.denoise_x1(
                    x_euler, t_vec2, x0, ctx, src_ridge, src_raw, src_mask, tg_feat, base_cond,
                    base_tgt_g, base_diff_g, u_lm, is_self, gene_svd,
                )
                v2 = (x1_hat2 - x_euler) / max(1.0 - t_next, 1e-3)
                x = x + 0.5 * dt * (v1 + v2)
        return row_zscore_torch(x)


def fit_fold_bases(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    scored_col_idx: np.ndarray,
    tg_rank: int = 64,
    tok_rank: int = 96,
    gene_rank: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_rn = np.zeros_like(x_imp, dtype=np.float64)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
    _, _, vt_tok = randomized_svd(x_rn_c, n_components=tok_rank, random_state=seed)
    _, s_g, vt_g = randomized_svd(x_rn_c, n_components=tg_rank, random_state=seed)
    v_gene = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)

    # In-fold 24-d co-expression identity for the 500 scored genes (strictly from training fold!)
    y500_rn = x_rn_c[:, scored_col_idx]
    _, s_500, vt_500 = randomized_svd(y500_rn, n_components=gene_rank, random_state=seed + 1)
    gene_svd_500 = vt_500.T * np.sqrt(np.maximum(s_500, 1e-8))[None, :]
    gene_svd_500 = (
        gene_svd_500 / np.maximum(np.std(gene_svd_500, axis=0, keepdims=True), 1e-6)
    ).astype(np.float32)

    b_mat = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    b_z = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(b_mat.std(axis=0, keepdims=True), 1e-6)
    tg_emb = np.hstack([v_gene, b_z, np.ones((x_imp.shape[1], 1), dtype=np.float64)]).astype(np.float32)
    return tg_emb, b_mat, vt_tok.astype(np.float32), gene_svd_500


def build_pack(
    meta_df: pd.DataFrame,
    by_gene: dict[str, dict[str, tuple[int, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    x_mean: np.ndarray,
    vt_tok: np.ndarray,
    scored_col_idx: np.ndarray,
    scored_genes: list[str],
    baseline_log: dict[str, np.ndarray],
    b_mat: np.ndarray,
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    tg_emb: np.ndarray,
    gene_to_col: dict[str, int],
) -> dict[str, np.ndarray]:
    n_rows = len(meta_df)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    sg2i = {g: i for i, g in enumerate(scored_genes)}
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
    base_tgt_g = np.zeros((n_rows, n_sc), dtype=np.float32)
    base_diff_g = np.zeros((n_rows, n_sc), dtype=np.float32)
    is_self = np.zeros((n_rows, n_sc), dtype=np.float32)

    b_sc_all = np.vstack([baseline_log[ln][scored_col_idx] for ln in ALL_LINES])
    b_sc_mean = b_sc_all.mean(axis=0)
    b_sc_by_ln = {ln: ((baseline_log[ln][scored_col_idx] - b_sc_all.mean()) / max(float(b_sc_all.std()), 1e-6)).astype(np.float32) for ln in ALL_LINES}
    b_diff_by_ln = {ln: ((baseline_log[ln][scored_col_idx] - b_sc_mean) / max(float(np.std(b_sc_all - b_sc_mean)), 1e-6)).astype(np.float32) for ln in ALL_LINES}

    xm_flat = x_mean.ravel()
    lines = meta_df["line"].to_numpy()
    genes = meta_df["target_gene"].to_numpy()

    for i in range(n_rows):
        t_ln, g = str(lines[i]), str(genes[i])
        line_oh[i, a2i[t_ln]] = 1.0
        u_lm[i] = u_lm_500[t_ln]
        base_tgt_g[i] = b_sc_by_ln[t_ln]
        base_diff_g[i] = b_diff_by_ln[t_ln]
        si = sg2i.get(g)
        if si is not None:
            is_self[i, si] = 1.0
        gc_ = gene_to_col.get(g)
        if gc_ is not None:
            tg_feat[i] = tg_emb[gc_]
            bt = float(baseline_log[t_ln][gc_])
            bm = float(np.mean(b_mat[gc_]))
            base3[i] = (bt, bt - bm, 1.0)

        recs = by_gene.get(g)
        if not recs:
            continue
        for s_ln, (sr, nc) in recs.items():
            if s_ln == t_ln:
                continue
            si_ln = a2i[s_ln]
            w = float(nc) / (float(nc) + 30.0)
            if s_ln in EXTRA_LINES:
                w *= 0.65
            v_norm = x_imp[sr] / line_rms[s_ln]
            v500 = v_norm[scored_col_idx]
            v500_c = v500 - float(np.mean(v500))
            v500_z = v500_c / max(float(np.std(v500_c)), 1e-8)
            z_tok = (v_norm - xm_flat) @ vt_tok.T
            rms_v = float(np.sqrt(np.mean(v_norm * v_norm)))
            c_src = float(np.dot(v_norm, u_lm_6546[s_ln]))
            src_tok[i, si_ln, :r_tok] = z_tok.astype(np.float32)
            src_tok[i, si_ln, r_tok:] = (math.log1p(float(nc)) / 7.0, math.log1p(rms_v), c_src, w)
            src_raw[i, si_ln] = v500_z.astype(np.float32)
            src_mask[i, si_ln] = 1.0
            src_w[i, si_ln] = w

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
        "base_tgt_g": base_tgt_g,
        "base_diff_g": base_diff_g,
        "u_lm": u_lm,
        "is_self": is_self,
    }


@torch.no_grad()
def predict_jackknife_tta(
    model: CrossGeneDiT,
    pack: dict[str, np.ndarray],
    src_ridge: np.ndarray,
    gene_svd_t: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 128,
    n_steps: int = 6,
) -> np.ndarray:
    """Full prediction + Jackknife Leave-One-Source-Out TTA (0.65 full + 0.35 drop-1 avg)."""
    n = len(src_ridge)
    out = np.zeros((n, src_ridge.shape[2]), dtype=np.float64)

    def _run_mask(mask_arr: np.ndarray) -> np.ndarray:
        preds = []
        for st in range(0, n, batch_size):
            en = min(st + batch_size, n)
            sl = slice(st, en)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p = model.sample_heun_ode(
                    torch.from_numpy(pack["src_tok"][sl]).to(device),
                    torch.from_numpy(mask_arr[sl]).to(device),
                    torch.from_numpy(pack["src_w"][sl]).to(device),
                    torch.from_numpy(src_ridge[sl]).to(device),
                    torch.from_numpy(pack["src_raw"][sl]).to(device),
                    torch.from_numpy(pack["tg_feat"][sl]).to(device),
                    torch.from_numpy(pack["base_cond"][sl]).to(device),
                    torch.from_numpy(pack["base_tgt_g"][sl]).to(device),
                    torch.from_numpy(pack["base_diff_g"][sl]).to(device),
                    torch.from_numpy(pack["u_lm"][sl]).to(device),
                    torch.from_numpy(pack["is_self"][sl]).to(device),
                    gene_svd_t,
                    n_steps=n_steps,
                )
            preds.append(p.float().cpu().numpy().astype(np.float64))
        return np.vstack(preds)

    base_mask = pack["src_mask"]
    p_full = _run_mask(base_mask)
    n_obs = base_mask.sum(axis=1)
    multi = n_obs >= 2.0
    if not np.any(multi):
        return row_zscore_np(p_full)

    # Leave-one-source-out jackknife for multi-source rows
    jk_sum = np.zeros_like(p_full)
    jk_cnt = np.zeros((n, 1), dtype=np.float64)
    for s_i in range(6):
        has_s = multi & (base_mask[:, s_i] > 0.5)
        if not np.any(has_s):
            continue
        idx_s = np.where(has_s)[0]
        m_sub = base_mask[idx_s].copy()
        m_sub[:, s_i] = 0.0
        sub_pack = {k: v[idx_s] for k, v in pack.items()}
        sub_ridge = src_ridge[idx_s]
        preds_s = []
        for st in range(0, len(idx_s), batch_size):
            en = min(st + batch_size, len(idx_s))
            sl = slice(st, en)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                p = model.sample_heun_ode(
                    torch.from_numpy(sub_pack["src_tok"][sl]).to(device),
                    torch.from_numpy(m_sub[sl]).to(device),
                    torch.from_numpy(sub_pack["src_w"][sl]).to(device),
                    torch.from_numpy(sub_ridge[sl]).to(device),
                    torch.from_numpy(sub_pack["src_raw"][sl]).to(device),
                    torch.from_numpy(sub_pack["tg_feat"][sl]).to(device),
                    torch.from_numpy(sub_pack["base_cond"][sl]).to(device),
                    torch.from_numpy(sub_pack["base_tgt_g"][sl]).to(device),
                    torch.from_numpy(sub_pack["base_diff_g"][sl]).to(device),
                    torch.from_numpy(sub_pack["u_lm"][sl]).to(device),
                    torch.from_numpy(sub_pack["is_self"][sl]).to(device),
                    gene_svd_t,
                    n_steps=n_steps,
                )
            preds_s.append(p.float().cpu().numpy().astype(np.float64))
        jk_sum[idx_s] += np.vstack(preds_s)
        jk_cnt[idx_s] += 1.0

    jk_avg = np.where(jk_cnt > 0, jk_sum / np.maximum(jk_cnt, 1.0), p_full)
    out = np.where(jk_cnt > 0, 0.65 * p_full + 0.35 * jk_avg, p_full)
    return row_zscore_np(out)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"=== Step 32: CrossGeneDiT (500-Gene Diffusion Transformer) | device={device} | bf16={use_bf16} ===", flush=True)

    data_dir = find_data_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    genes_df = pd.read_csv(data_dir / "genes.csv")
    base_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")

    gene_cols = [c for c in train_df.columns if c not in META_COLS]
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=1)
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

    # Full-train imputed matrix & by_gene_full for test queries (zero leakage!)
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
    n_splits = 10
    n_seeds = 3
    n_epochs = 85
    swa_start = 62
    batch_size = 64

    val_idx_list, fold_id_list, k_scored_list, oof_list, var_list = [], [], [], [], []
    te_accum = np.zeros((len(test_df), n_sc), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        # Fold-strict imputation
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

        # Keep training rows that have >= 1 other source line
        has_src_tr = np.array(
            [any(s != str(ln) for s in by_gene_tr.get(str(g), {})) for ln, g in zip(meta_tr["line"], meta_tr["target_gene"])],
            dtype=bool,
        )
        use_pos = np.where(has_src_tr)[0]
        meta_use = meta_tr.iloc[use_pos].reset_index(drop=True)

        tg_emb, b_mat, vt_tok, gene_svd_500 = fit_fold_bases(
            x_imp_tr, line_rows_tr, baseline_log, scored_col_idx, seed=42 + fold_id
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
            scored_col_idx, scored_genes, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_va = build_pack(
            meta_va, by_gene_tr, x_imp_tr, line_rms_tr, x_mean_tr, vt_tok,
            scored_col_idx, scored_genes, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_te = build_pack(
            test_df, by_gene_full, x_imp_full, line_rms_full, x_mean_tr, vt_tok,
            scored_col_idx, scored_genes, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )

        # Targets & WLS weights (exact n_cells / (n_cells + 30), extra_line 0.35x)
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

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        is_ex = meta_use["extra_line"].to_numpy(dtype=bool)
        w_tr = (nc_arr / (nc_arr + 30.0)) * np.where(is_ex, 0.35, 1.0)
        w_tr = w_tr.astype(np.float32)

        # Precompute top-20 cosine neighbors within each line for BioAug Mixup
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
            sub_u = rp_u[rows_l]
            sim = sub_u @ sub_u.T
            np.fill_diagonal(sim, -1e9)
            k_nn = min(20, len(rows_l) - 1)
            top_l = np.argpartition(-sim, kth=k_nn - 1, axis=1)[:, :k_nn]
            for j, r_orig in enumerate(rows_l):
                nn_idx[r_orig, :k_nn] = rows_l[top_l[j]]
                if k_nn < 20:
                    nn_idx[r_orig, k_nn:] = rows_l[top_l[j, 0]]

        # GPU tensors for fast epoch training
        t_src_tok = torch.from_numpy(pack_tr["src_tok"]).to(device)
        t_src_raw = torch.from_numpy(pack_tr["src_raw"]).to(device)
        t_src_mask = torch.from_numpy(pack_tr["src_mask"]).to(device)
        t_src_w = torch.from_numpy(pack_tr["src_w"]).to(device)
        t_src_ridge = torch.from_numpy(ridge_tr).to(device)
        t_tg_feat = torch.from_numpy(pack_tr["tg_feat"]).to(device)
        t_base_cond = torch.from_numpy(pack_tr["base_cond"]).to(device)
        t_base_tgt_g = torch.from_numpy(pack_tr["base_tgt_g"]).to(device)
        t_base_diff_g = torch.from_numpy(pack_tr["base_diff_g"]).to(device)
        t_u_lm = torch.from_numpy(pack_tr["u_lm"]).to(device)
        t_is_self = torch.from_numpy(pack_tr["is_self"]).to(device)
        t_y_zero = torch.from_numpy(y_tr_zero).to(device)
        t_y_norm = torch.from_numpy(y_tr_norm).to(device)
        t_y_mask = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w_tr = torch.from_numpy(w_tr).to(device)
        t_nn_idx = torch.from_numpy(nn_idx).to(device)
        gene_svd_t = torch.from_numpy(gene_svd_500).to(device)

        va_seeds, te_seeds = [], []
        for s_i in range(n_seeds):
            seed_cur = 1000 + fold_id * 31 + s_i * 107
            torch.manual_seed(seed_cur)
            np.random.seed(seed_cur)

            model = CrossGeneDiT(
                tok_dim=pack_tr["src_tok"].shape[-1],
                tg_dim=pack_tr["tg_feat"].shape[-1],
                base_cond_dim=pack_tr["base_cond"].shape[-1],
                gene_svd_dim=gene_svd_500.shape[-1],
                n_scored=n_sc,
                d_model=96,
                n_heads=4,
                n_layers=3,
                dropout=0.16,
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=8e-5)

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
                    s_mask = apply_line_subset_dropout(t_src_mask[idx], p_row=0.50, p_drop=0.35)
                    s_w = t_src_w[idx]
                    s_ridge = t_src_ridge[idx]
                    tg_f = t_tg_feat[idx]
                    b_cond = t_base_cond[idx]
                    bt_g = t_base_tgt_g[idx]
                    bd_g = t_base_diff_g[idx]
                    u_b = t_u_lm[idx]
                    self_b = t_is_self[idx]
                    y_z = t_y_zero[idx]
                    y_n = t_y_norm[idx]
                    y_m = t_y_mask[idx]
                    w_b = t_w_tr[idx]

                    # BioAug Top-20 Nearest-Neighbor Mixup (30% of rows)
                    do_mix = torch.rand((bsz_c,), device=device) < 0.30
                    if torch.any(do_mix):
                        mi = torch.where(do_mix)[0]
                        nn_col = torch.randint(0, 20, (len(mi),), device=device)
                        nb = t_nn_idx[idx[mi], nn_col]
                        lam = torch.empty((len(mi), 1), device=device).uniform_(0.65, 0.90)
                        lam3 = lam.unsqueeze(-1)
                        s_tok = s_tok.clone()
                        s_raw = s_raw.clone()
                        s_ridge = s_ridge.clone()
                        tg_f = tg_f.clone()
                        y_z = y_z.clone()
                        y_n = y_n.clone()
                        y_m = y_m.clone()
                        s_tok[mi] = lam3 * s_tok[mi] + (1.0 - lam3) * t_src_tok[nb]
                        s_raw[mi] = lam3 * s_raw[mi] + (1.0 - lam3) * t_src_raw[nb]
                        s_ridge[mi] = lam3 * s_ridge[mi] + (1.0 - lam3) * t_src_ridge[nb]
                        tg_f[mi] = lam * tg_f[mi] + (1.0 - lam) * t_tg_feat[nb]
                        y_z[mi] = lam * y_z[mi] + (1.0 - lam) * t_y_zero[nb]
                        y_n[mi] = lam * y_n[mi] + (1.0 - lam) * t_y_norm[nb]
                        y_m[mi] = y_m[mi] * t_y_mask[nb]

                    # Sample Rectified Flow Bridge time t (15% exact t=0, 85% logit-normal on (0, 1))
                    t_draw = torch.sigmoid(torch.randn((bsz_c,), device=device) * 0.9)
                    zero_t = torch.rand((bsz_c,), device=device) < 0.15
                    t_cur = torch.where(zero_t, torch.zeros_like(t_draw), t_draw)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        ctx, x0 = model.encode_context_and_anchor(s_tok, s_mask, s_w, s_ridge, tg_f, b_cond)
                        bridge_sig = 0.25 * torch.sqrt((t_cur * (1.0 - t_cur)).clamp(min=0.0))
                        x_t = (
                            (1.0 - t_cur[:, None]) * x0.detach()
                            + t_cur[:, None] * y_n
                            + bridge_sig[:, None] * torch.randn_like(x0)
                        )
                        # Zero-mask self-KD / NaN entries in x_t to prevent target leakage into input!
                        x_t = torch.where(y_m > 0.5, x_t, x0.detach())
                        x1_pred = model.denoise_x1(
                            x_t, t_cur, x0, ctx, s_ridge, s_raw, s_mask, tg_f, b_cond,
                            bt_g, bd_g, u_b, self_b, gene_svd_t,
                        )
                        loss = masked_pearson_mse_loss(x1_pred.float(), y_z, y_n, y_m, w_b, mse_weight=0.12)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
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
            va_seeds.append(predict_jackknife_tta(model, pack_va, ridge_va, gene_svd_t, device, use_bf16))
            te_seeds.append(predict_jackknife_tta(model, pack_te, ridge_te, gene_svd_t, device, use_bf16))

        va_stack = np.stack(va_seeds, axis=0)
        va_ens = row_zscore_np(np.mean(va_stack, axis=0))
        var_va = np.mean(np.var(va_stack, axis=0), axis=1)
        te_ens = row_zscore_np(np.mean(np.stack(te_seeds, axis=0), axis=0))
        te_accum += te_ens / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_f, _ = score_pearson(y_va_true, va_ens, tg_va, scored_genes)
        sc_s0, _ = score_pearson(y_va_true, va_seeds[0], tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array([int(tr_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64)

        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_list.append(va_ens)
        var_list.append(var_va)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): seed0={sc_s0:.5f} | 3-seed+TTA={sc_f:.5f}",
            flush=True,
        )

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

    print(f"\n=== Step 32 CrossGeneDiT Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson (30 DiT nets + Heun ODE + TTA): {sc_all:.5f} | {per_line}", flush=True)

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step32_gpu_crossgene_dit_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_all.astype(np.float32),
        pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_crossgene_dit.json").write_text(
        json.dumps({"step32_crossgene_dit": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat(
        [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)],
        axis=1,
    )
    sub_path = out_dir / "SUB-053_step32_gpu_crossgene_dit.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

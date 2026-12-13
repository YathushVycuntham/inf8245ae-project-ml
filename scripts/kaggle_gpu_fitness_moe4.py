"""Kaggle T4 GPU Trainer — Step 27: Fitness-Aware 4-Expert MoE + Full-Train Test Lookup.

Strictly in-curriculum (Lectures 2, 5, 6, 7, 10, 11) upgrade to Step 26 (0.66981 CV):
  1. Test-Time Source-Drop Bug Fix (zero leakage):
     All fold parameters (SVD, Ridge pair weights, scalers, network weights) are fit
     strictly on fold f's training split ``meta_tr``, while test inference (``te_pack``,
     ``te_ridge``, ``t_x_src_full``) queries ALL observed source lines in ``train.parquet``
     (``by_gene_full``) — eliminating the 20%-30% fold-level source-dropping bug affecting
     67.1% of ``test.csv`` (k_scored in {2, 3}).
  2. Biological Fitness / Essentiality Features (``z_log_nc``):
     Adds per-line z-scored ``log1p(n_cells)`` (plus dynamic mean/min across active
     sources), source ``u_lm`` stress projections ``src_c``, and ``target_symbol``
     gene-family prefix indicators directly into ``cond``, source tokens, and ``c_head``.
  3. Bayes-Optimal Inverse-Variance Loss Weighting:
     Uses ``nc / (nc + 30.0)`` matching pseudo-bulk variance ``~ 1 / n_cells`` (Lecture 2 WLS).
  4. T4 Tensor-Core AMP FP16 forward pass with FP32 masked-Pearson loss (~2x speedup).

Matches ``knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)`` bit-for-bit.
"""

from __future__ import annotations

import copy
import json
import math
import re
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


def extract_symbol_prefix(sym: str) -> str:
    m = re.match(r"^([A-Z]{2,5})", str(sym).upper())
    return m.group(1) if m else ""


def build_symbol_prefix_vocab(meta_tr: pd.DataFrame, min_count: int = 18) -> list[str]:
    counts: dict[str, int] = {}
    for sym in meta_tr["target_symbol"].astype(str):
        pref = extract_symbol_prefix(sym)
        if pref:
            counts[pref] = counts.get(pref, 0) + 1
    top = sorted([(p, c) for p, c in counts.items() if c >= min_count], key=lambda kv: (-kv[1], kv[0]))
    return [p for p, _ in top[:40]]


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
    xf = x.float()
    c = xf - xf.mean(dim=1, keepdim=True)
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
    pred = pred.float()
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
    x_imp_full: np.ndarray,
    by_gene_full: dict[str, dict[str, tuple[int, float]]],
    scored_col_idx: np.ndarray,
    scored_genes: list[str],
    alpha_grid: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 30-pair exact-LOO Ridge strictly on fold tr; infer test using by_gene_full."""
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

    def pack_ridge(
        meta_df: pd.DataFrame,
        src_lookup: dict[str, dict[str, tuple[int, float]]],
        src_mat: np.ndarray,
        is_train: bool,
    ) -> np.ndarray:
        out = np.zeros((len(meta_df), 6, n_sc), dtype=np.float32)
        for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
            t_ln, sg = str(t_line), str(g)
            recs = src_lookup.get(sg)
            if not recs:
                continue
            for s_ln, (sr, _) in recs.items():
                if s_ln == t_ln:
                    continue
                if is_train and (s_ln, t_ln, sg) in loo_lookup:
                    out[i, a2i[s_ln]] = loo_lookup[(s_ln, t_ln, sg)]
                elif (s_ln, t_ln) in pair_wb:
                    wp, bp = pair_wb[(s_ln, t_ln)]
                    pred = src_mat[sr] @ wp + bp
                    pc = pred - float(np.mean(pred))
                    out[i, a2i[s_ln]] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)
        return out

    return (
        pack_ridge(meta_use, by_gene, x_imp, is_train=True),
        pack_ridge(meta_va, by_gene, x_imp, is_train=False),
        pack_ridge(meta_te, by_gene_full, x_imp_full, is_train=False),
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


class SubspaceExpertTrunk(nn.Module):
    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int,
        hidden_dim: int,
        bottleneck_dim: int,
        dropout: float = 0.15,
        in_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.b1 = FiLMResBlock(hidden_dim, cond_dim, dropout)
        self.b2 = FiLMResBlock(hidden_dim, cond_dim, dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_scored = nn.Linear(bottleneck_dim, n_scored)
        self.head_aux = nn.Linear(bottleneck_dim, aux_dim)
        self.c_head = nn.Sequential(
            nn.Linear(bottleneck_dim + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor, u_lm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.b2(self.b1(h, cond), cond)
        b = self.bottleneck(self.norm_out(h))
        y_sc = self.head_scored(b) + self.c_head(torch.cat([b, cond], dim=-1)) * u_lm
        return y_sc, self.head_aux(b)


class BilinearGenePriorExpert(nn.Module):
    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        gene_feat_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        hidden_dim: int = 512,
        latent_dim: int = 160,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.b1 = FiLMResBlock(hidden_dim, cond_dim, dropout)
        self.b2 = FiLMResBlock(hidden_dim, cond_dim, dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.pert_latent = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gene_enc = nn.Sequential(
            nn.Linear(gene_feat_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, latent_dim),
        )
        self.gene_bias = nn.Parameter(torch.zeros(1, n_scored))
        self.base_mod = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.base_mod[-1].weight)
        nn.init.zeros_(self.base_mod[-1].bias)
        self.c_head = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)
        self.head_aux = nn.Linear(latent_dim, aux_dim)
        self.scale = 1.0 / math.sqrt(latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
        g_out_feats: torch.Tensor,
        b_line_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.b2(self.b1(h, cond), cond)
        z = self.pert_latent(self.norm_out(h))
        g_key = self.gene_enc(g_out_feats)
        y_bilin = (z @ g_key.T) * self.scale + self.gene_bias
        b_tgt = cond[:, :6] @ b_line_out
        z_c = torch.cat([z, cond], dim=-1)
        y_sc = y_bilin + self.base_mod(z_c) * b_tgt + self.c_head(z_c) * u_lm
        return y_sc, self.head_aux(z)


class FitnessUnified4ExpertMoEResNet(nn.Module):
    """4-Expert MoE with Fitness (z_log_nc), Source Stress, and Gene-Family Priors."""

    def __init__(
        self,
        line_feat_dim: int,
        base_in_dim: int,
        raw_dim: int,
        tg_dim: int,
        cond_dim: int,
        gene_feat_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        d_attn: int = 128,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.d_attn = d_attn

        self.src_id_emb = nn.Parameter(torch.randn(1, 6, d_attn) * 0.02)
        self.k_proj = nn.Linear(line_feat_dim, d_attn)
        self.v_proj = nn.Linear(line_feat_dim, d_attn)
        self.q_proj = nn.Sequential(
            nn.Linear(cond_dim + tg_dim, d_attn),
            nn.LayerNorm(d_attn),
            nn.SiLU(),
            nn.Linear(d_attn, d_attn),
        )
        self.attn_norm = nn.LayerNorm(d_attn)

        self.exp_svd = SubspaceExpertTrunk(
            in_dim=base_in_dim + d_attn,
            cond_dim=cond_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=640,
            bottleneck_dim=320,
            dropout=0.15,
            in_dropout=0.12,
        )
        self.exp_raw = SubspaceExpertTrunk(
            in_dim=raw_dim + tg_dim + cond_dim,
            cond_dim=cond_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=768,
            bottleneck_dim=384,
            dropout=0.15,
            in_dropout=0.55,
        )
        self.exp_ridge = SubspaceExpertTrunk(
            in_dim=n_scored + tg_dim + cond_dim + d_attn,
            cond_dim=cond_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=512,
            bottleneck_dim=256,
            dropout=0.15,
            in_dropout=0.25,
        )
        self.ridge_res_scale = nn.Parameter(torch.tensor(0.5))

        self.exp_bilin = BilinearGenePriorExpert(
            in_dim=base_in_dim + d_attn,
            cond_dim=cond_dim,
            gene_feat_dim=gene_feat_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=512,
            latent_dim=160,
            dropout=0.15,
        )

        self.router = nn.Sequential(
            nn.Linear(cond_dim + tg_dim + d_attn, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(
        self,
        line_tokens: torch.Tensor,
        line_mask: torch.Tensor,
        static_w: torch.Tensor,
        raw_per_src: torch.Tensor,
        ridge_per_src: torch.Tensor,
        x_base: torch.Tensor,
        tg_prior: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
        t_xm: torch.Tensor,
        t_raw_std: torch.Tensor,
        g_out_feats: torch.Tensor,
        b_line_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        bsz = line_tokens.shape[0]
        k = (self.k_proj(line_tokens) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(line_tokens).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([cond, tg_prior], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)

        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        mask_2d = line_mask.unsqueeze(-1)
        logits = logits.masked_fill(mask_2d < 0.5, -1e4)
        attn = torch.softmax(logits.float(), dim=1).to(logits.dtype) * mask_2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ctx = self.attn_norm((attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn))

        w_stat = static_w * line_mask
        w_stat = w_stat / w_stat.sum(dim=1, keepdim=True).clamp(min=1e-8)
        w_pool = 0.5 * w_stat + 0.5 * attn.mean(dim=-1)

        xb_in = x_base + 0.10 * torch.randn_like(x_base) if self.training else x_base
        xb_ctx = torch.cat([xb_in, ctx], dim=-1)
        y1, a1 = self.exp_svd(xb_ctx, cond, u_lm)

        raw_pooled = (w_pool.unsqueeze(-1) * raw_per_src).sum(dim=1)
        raw_s = (raw_pooled - t_xm) / t_raw_std
        if self.training:
            raw_s = raw_s + 0.10 * torch.randn_like(raw_s)
        y2, a2 = self.exp_raw(torch.cat([raw_s, tg_prior, cond], dim=-1), cond, u_lm)

        r_clean = (w_pool.unsqueeze(-1) * ridge_per_src).sum(dim=1)
        r_in = r_clean + 0.08 * torch.randn_like(r_clean) if self.training else r_clean
        y3_delta, a3 = self.exp_ridge(torch.cat([r_in, tg_prior, cond, ctx], dim=-1), cond, u_lm)
        y3 = self.ridge_res_scale * r_clean + y3_delta

        y4, a4 = self.exp_bilin(xb_ctx, cond, u_lm, g_out_feats, b_line_out)

        g = torch.softmax(self.router(torch.cat([cond, tg_prior, ctx], dim=-1)).float(), dim=-1)
        y_moe = (
            g[:, 0:1] * row_zscore_torch(y1)
            + g[:, 1:2] * row_zscore_torch(y2)
            + g[:, 2:3] * row_zscore_torch(y3)
            + g[:, 3:4] * row_zscore_torch(y4)
        )
        return y_moe, (y1, y2, y3, y4), (a1, a2, a3, a4)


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
    lnc_mu: dict[str, float],
    lnc_sd: dict[str, float],
    pref_vocab: list[str],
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
    p2i = {p: i for i, p in enumerate(pref_vocab)}
    n_pref = len(pref_vocab)
    r_in = vt_in.shape[0]
    r_tok = vt_tok.shape[0]
    n_sc = len(scored_col_idx)

    src_z = np.zeros((n_rows, 6, r_in), dtype=np.float32)
    src_sk = np.zeros((n_rows, 6, n_sc), dtype=np.float32)
    src_w = np.zeros((n_rows, 6), dtype=np.float32)
    src_rel = np.zeros((n_rows, 6), dtype=np.float32)
    src_str = np.zeros((n_rows, 6), dtype=np.float32)
    src_lnc = np.zeros((n_rows, 6), dtype=np.float32)
    src_c = np.zeros((n_rows, 6), dtype=np.float32)
    src_tok = np.zeros((n_rows, 6, r_tok + 5), dtype=np.float32)
    src_mask = np.zeros((n_rows, 6), dtype=np.float32)
    src_ridx = np.zeros((n_rows, 6), dtype=np.int64)

    line_oh = np.zeros((n_rows, 6), dtype=np.float32)
    base3 = np.zeros((n_rows, 3), dtype=np.float32)
    tg_feat = np.zeros((n_rows, tg_emb.shape[1] + n_pref), dtype=np.float32)
    u_lm = np.zeros((n_rows, n_sc), dtype=np.float32)

    xm_flat = x_mean.ravel()
    lines = meta_df["line"].to_numpy()
    genes = meta_df["target_gene"].to_numpy()
    syms = meta_df["target_symbol"].astype(str).to_numpy()

    for i in range(n_rows):
        t_line, gene, sym = str(lines[i]), str(genes[i]), str(syms[i])
        line_oh[i, a2i[t_line]] = 1.0
        u_lm[i] = u_lm_500[t_line]
        g_col = gene_to_col.get(gene)
        if g_col is not None:
            tg_feat[i, : tg_emb.shape[1]] = tg_emb[g_col]
            tb = float(baseline_log[t_line][g_col])
            all_b = float(np.mean(b_mat[g_col]))
            base3[i] = [tb, tb - all_b, 1.0]
        p_idx = p2i.get(extract_symbol_prefix(sym))
        if p_idx is not None:
            tg_feat[i, tg_emb.shape[1] + p_idx] = 1.0

        recs = by_gene.get(gene)
        if not recs:
            continue
        for s_line, (r_idx, nc) in recs.items():
            if s_line == t_line:
                continue
            s_idx = a2i[s_line]
            rel = float(nc) / (float(nc) + 30.0)
            lnc_z = float(
                np.clip((math.log1p(float(nc)) - lnc_mu[s_line]) / lnc_sd[s_line], -4.0, 4.0)
            )
            w = rel * (0.65 if s_line in EXTRA_LINES else 1.0)
            v_norm = x_imp[r_idx] / line_rms[s_line]
            v_rms = float(np.sqrt(np.mean(v_norm * v_norm)))
            v_c = v_norm - float(np.mean(v_norm))
            v_std = max(float(np.sqrt(np.mean(v_c * v_c))), 1e-6)
            v_unit = v_c / max(float(np.linalg.norm(v_c)), 1e-8)
            c_proj_s = float(np.dot(v_unit, u_lm_6546[s_line]))

            src_z[i, s_idx] = ((v_norm - xm_flat) @ vt_in.T).astype(np.float32)
            src_sk[i, s_idx] = v_norm[scored_col_idx].astype(np.float32)
            src_w[i, s_idx] = w
            src_rel[i, s_idx] = rel
            src_str[i, s_idx] = float(np.log1p(v_rms))
            src_lnc[i, s_idx] = lnc_z
            src_c[i, s_idx] = c_proj_s
            src_mask[i, s_idx] = 1.0
            src_ridx[i, s_idx] = int(r_idx)

            tok_96 = ((v_c / (v_std + 0.5)) @ vt_tok.T).astype(np.float32)
            src_tok[i, s_idx, :r_tok] = tok_96
            src_tok[i, s_idx, r_tok] = rel
            src_tok[i, s_idx, r_tok + 1] = float(np.log1p(v_rms))
            src_tok[i, s_idx, r_tok + 2] = c_proj_s
            src_tok[i, s_idx, r_tok + 3] = float(np.dot(v_unit, line_mean_unit[t_line]))
            src_tok[i, s_idx, r_tok + 4] = lnc_z

    return (
        src_z,      # 0
        src_sk,     # 1
        src_w,      # 2
        src_rel,    # 3
        src_str,    # 4
        src_tok,    # 5
        src_mask,   # 6
        src_ridx,   # 7
        line_oh,    # 8
        base3,      # 9
        tg_feat,    # 10
        u_lm,       # 11
        src_lnc,    # 12
        src_c,      # 13
    )


def predict_moe4_jackknife(
    net: nn.Module,
    pack_t: list[torch.Tensor],
    ridge_t: torch.Tensor,
    t_x_src: torch.Tensor,
    t_xm: torch.Tensor,
    t_raw_std: torch.Tensor,
    t_g_out: torch.Tensor,
    t_b_line_out: torch.Tensor,
    agg_svd_fn,
    use_amp: bool,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    net.eval()
    n_rows = pack_t[0].shape[0]

    def fwd_all(slc: list[torch.Tensor]):
        pm_l, p1_l, p2_l, p3_l, p4_l = [], [], [], [], []
        with torch.no_grad():
            for cs in range(0, n_rows, chunk_size):
                ce = min(cs + chunk_size, n_rows)
                sub = [t[cs:ce] for t in slc]
                xb, cd, tk, lm = agg_svd_fn(sub)
                raw_ps = t_x_src[sub[7]]
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    ym, (y1, y2, y3, y4), _ = net(
                        tk, lm, sub[2], raw_ps, ridge_t[cs:ce], xb, sub[10], cd, sub[11],
                        t_xm, t_raw_std, t_g_out, t_b_line_out,
                    )
                pm_l.append(ym.float().cpu().numpy().astype(np.float64))
                p1_l.append(y1.float().cpu().numpy().astype(np.float64))
                p2_l.append(y2.float().cpu().numpy().astype(np.float64))
                p3_l.append(y3.float().cpu().numpy().astype(np.float64))
                p4_l.append(y4.float().cpu().numpy().astype(np.float64))
        return (
            row_zscore_np(np.vstack(pm_l)),
            row_zscore_np(np.vstack(p1_l)),
            row_zscore_np(np.vstack(p2_l)),
            row_zscore_np(np.vstack(p3_l)),
            row_zscore_np(np.vstack(p4_l)),
        )

    p_full, e1_f, e2_f, e3_f, e4_f = fwd_all(pack_t)
    sm_orig = pack_t[6]
    n_src_t = sm_orig.sum(dim=1)
    n_src_np = n_src_t.cpu().numpy()
    p_sum = 2.0 * p_full
    w_sum = np.full((n_rows, 1), 2.0, dtype=np.float64)
    for s_drop in range(6):
        has_s_t = (sm_orig[:, s_drop] > 0.5) & (n_src_t >= 2.0)
        if not bool(has_s_t.any().item()):
            continue
        sm_d = sm_orig.clone()
        sm_d[has_s_t, s_drop] = 0.0
        slc = [sm_d if i == 6 else t for i, t in enumerate(pack_t)]
        p_d, _, _, _, _ = fwd_all(slc)
        w_d = np.where(has_s_t.cpu().numpy(), 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
        p_sum += w_d * p_d
        w_sum += w_d
    return p_full, row_zscore_np(p_sum / w_sum), (e1_f, e2_f, e3_f, e4_f)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"=== Step 27 Fitness-Aware 4-Expert MoE GPU Trainer | device={device} amp={use_amp} ===",
        flush=True,
    )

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

    # Full-train source index map for ZERO-LEAKAGE test inference (fixes 67.1% source-drop bug!)
    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    line_rows_full: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
    for r_i, (ln, g, nc) in enumerate(
        zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])
    ):
        s_ln, s_g = str(ln), str(g)
        line_rows_full[s_ln].append(r_i)
        by_gene_full.setdefault(s_g, {})[s_ln] = (r_i, float(nc))

    b_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")[gene_cols]
    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    b_line_out_np = np.vstack([baseline_log[ln][scored_col_idx] for ln in ALL_LINES])
    b_line_out_np = (b_line_out_np - b_line_out_np.mean(axis=1, keepdims=True)) / np.maximum(
        b_line_out_np.std(axis=1, keepdims=True), 1e-6
    )
    t_b_line_out = torch.from_numpy(b_line_out_np.astype(np.float32)).to(device)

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
    query_cols = ["line", "target_gene", "target_symbol"]
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    val_idx_list, fold_id_list, k_scored_list = [], [], []
    oof_p_list, var_p_list = [], []
    te_p_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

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

        # Per-line log1p(n_cells) fitness standardization strictly inside meta_tr
        lnc_mu: dict[str, float] = {}
        lnc_sd: dict[str, float] = {}
        for ln in ALL_LINES:
            vals = np.log1p(
                meta_tr.loc[meta_tr["line"] == ln, "n_cells"].to_numpy(dtype=np.float64)
            )
            lnc_mu[ln] = float(vals.mean()) if len(vals) else 0.0
            lnc_sd[ln] = max(float(vals.std()), 1e-6) if len(vals) else 1.0

        pref_vocab = build_symbol_prefix_vocab(meta_tr, min_count=18)

        x_imp = np.where(np.isnan(x_tr), 0.0, x_tr).astype(np.float64)
        col_m_by_line: dict[str, np.ndarray] = {}
        for ln, rows in line_rows.items():
            if not rows:
                continue
            sub = x_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            col_m_by_line[ln] = col_m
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

        # Full-train imputed source matrix for test inference ONLY (using fold f's col_m & line_rms)
        x_imp_full = np.where(np.isnan(x_all), 0.0, x_all).astype(np.float64)
        x_src_norm_full = np.zeros_like(x_imp_full, dtype=np.float32)
        for ln, rows_f in line_rows_full.items():
            if not rows_f:
                continue
            sub_f = x_all[rows_f]
            col_m = col_m_by_line[ln]
            nan_f = np.isnan(sub_f)
            if np.any(nan_f):
                x_imp_full[rows_f] = np.where(nan_f, col_m[None, :], sub_f)
            x_src_norm_full[rows_f] = (x_imp_full[rows_f] / line_rms[ln]).astype(np.float32)

        tg_emb, b_mat, vt_tok = fit_tg_and_tok_basis(
            x_imp, line_rows, baseline_log, tg_rank=64, tok_rank=96, seed=42
        )
        t_g_out = torch.from_numpy(tg_emb[scored_col_idx, :70]).to(device)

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
            meta_use, by_gene, x_imp, line_rms, lnc_mu, lnc_sd, pref_vocab,
            xm, vt_in, vt_tok, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        va_pack = build_per_source_pack(
            meta_va, by_gene, x_imp, line_rms, lnc_mu, lnc_sd, pref_vocab,
            xm, vt_in, vt_tok, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        # TEST PACK USES by_gene_full + x_imp_full (ZERO test-time source dropping!)
        te_pack = build_per_source_pack(
            test_df[query_cols], by_gene_full, x_imp_full, line_rms, lnc_mu, lnc_sd, pref_vocab,
            xm, vt_in, vt_tok, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        tr_ridge, va_ridge, te_ridge = build_per_source_loo_ridge(
            meta_use, meta_va, test_df[query_cols], x_tr, x_imp, by_gene,
            x_imp_full, by_gene_full, scored_col_idx, scored_genes,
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
        t_x_src_full = torch.from_numpy(x_src_norm_full).to(device)

        def agg_svd(pack_slice):
            sz, ssk, sw, srel, sst, stk, sm, _, loh, b3, tg, _, slnc, sc = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            z_a = (w_eff.unsqueeze(-1) * sz).sum(dim=1) / den / t_z_std
            sk_a = (w_eff.unsqueeze(-1) * ssk).sum(dim=1) / den / t_sk_std
            sm_cnt = sm.sum(dim=1, keepdim=True).clamp(min=1.0)
            lnc_m = slnc * sm
            lnc_mean = lnc_m.sum(dim=1, keepdim=True) / sm_cnt
            lnc_min = torch.where(sm > 0.5, slnc, torch.full_like(slnc, 10.0)).min(
                dim=1, keepdim=True
            ).values
            lnc_min = torch.where(sm.sum(dim=1, keepdim=True) > 0.5, lnc_min, torch.zeros_like(lnc_min))
            cd = torch.cat(
                [loh, srel * sm, sst * sm, lnc_m, lnc_mean, lnc_min, sc * sm, b3], dim=1
            )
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

        # Bayes-optimal inverse-variance reliability weight (var ~ 1 / n_cells)
        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        rel_w = nc / (nc + 30.0)
        sw_f32 = np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35 * rel_w, rel_w)

        t_yt = torch.from_numpy(yt_f32).to(device)
        t_yn = torch.from_numpy(yn_f32).to(device)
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

        tg_dim = tr_pack[10].shape[1]
        cond_dim = 35
        n_rows = len(meta_use)
        batch_size = 256
        epochs = 165
        n_seeds = 6

        va_full_seeds, va_tta_seeds, te_tta_seeds = [], [], []
        e1_seeds, e2_seeds, e3_seeds, e4_seeds = [], [], [], []
        for s_idx in range(n_seeds):
            seed = 27042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            net = FitnessUnified4ExpertMoEResNet(
                line_feat_dim=101,
                base_in_dim=160 + len(scored_genes) + tg_dim + cond_dim,
                raw_dim=len(gene_cols),
                tg_dim=tg_dim,
                cond_dim=cond_dim,
                gene_feat_dim=70,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            swa_net = copy.deepcopy(net)
            swa_n = 0
            opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=0.12)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            for ep in range(1, epochs + 1):
                if ep <= 125:
                    lr_cur = 0.40e-3 + 0.5 * (1.8e-3 - 0.40e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 125.0)
                    )
                else:
                    lr_cur = 0.40e-3
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                net.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xb, cdb, tkb, lmb = agg_svd(slc)
                    raw_ps = t_x_src[slc[7]]
                    r_ps = t_tr_ridge[idx]
                    swb, tgb, ub = slc[2], slc[10], slc[11]
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]

                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xb2, cdb2, tkb2, lmb2 = agg_svd(slc2)
                        raw_ps2 = t_x_src[slc2[7]]
                        xb = lam * xb + (1.0 - lam) * xb2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        swb = lam * swb + (1.0 - lam) * slc2[2]
                        raw_ps = lam * raw_ps + (1.0 - lam) * raw_ps2
                        r_ps = lam * r_ps + (1.0 - lam) * t_tr_ridge[j_g]
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        ym, (y1, y2, y3, y4), (a1, a2, a3, a4) = net(
                            tkb, lmb, swb, raw_ps, r_ps, xb, tgb, cdb, ub,
                            t_xm, t_raw_std, t_g_out, t_b_line_out,
                        )
                    with torch.amp.autocast("cuda", enabled=False):
                        loss_m = masked_pearson_mse_loss(ym, ytb, ynb, mb, wb, mse_weight=0.05)
                        loss_e = (
                            masked_pearson_mse_loss(y1, ytb, ynb, mb, wb, mse_weight=0.10)
                            + masked_pearson_mse_loss(y2, ytb, ynb, mb, wb, mse_weight=0.10)
                            + masked_pearson_mse_loss(y3, ytb, ynb, mb, wb, mse_weight=0.10)
                            + masked_pearson_mse_loss(y4, ytb, ynb, mb, wb, mse_weight=0.10)
                        )
                        loss_aux = (
                            torch.mean((a1.float() - yab) ** 2)
                            + torch.mean((a2.float() - yab) ** 2)
                            + torch.mean((a3.float() - yab) ** 2)
                            + torch.mean((a4.float() - yab) ** 2)
                        )
                        loss = loss_m + 0.25 * loss_e + 0.12 * loss_aux
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()

                if ep >= 125:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            p_va_f, p_va_t, (e1_f, e2_f, e3_f, e4_f) = predict_moe4_jackknife(
                swa_net, va_t, t_va_ridge, t_x_src, t_xm, t_raw_std, t_g_out, t_b_line_out,
                agg_svd, use_amp,
            )
            _, p_te_t, _ = predict_moe4_jackknife(
                swa_net, te_t, t_te_ridge, t_x_src_full, t_xm, t_raw_std, t_g_out, t_b_line_out,
                agg_svd, use_amp,
            )
            va_full_seeds.append(p_va_f)
            va_tta_seeds.append(p_va_t)
            te_tta_seeds.append(p_te_t)
            e1_seeds.append(e1_f)
            e2_seeds.append(e2_f)
            e3_seeds.append(e3_f)
            e4_seeds.append(e4_f)

        va_p_stack = np.stack(va_tta_seeds, axis=0)
        va_p = np.mean(va_p_stack, axis=0)
        var_p = np.mean(np.var(va_p_stack, axis=0), axis=1)
        te_p_accum += np.mean(np.stack(te_tta_seeds, axis=0), axis=0) / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_pf, _ = score_pearson(y_va_true, np.mean(va_full_seeds, axis=0), tg_va, scored_genes)
        sc_pt, _ = score_pearson(y_va_true, va_p, tg_va, scored_genes)
        sc_e1, _ = score_pearson(y_va_true, np.mean(e1_seeds, axis=0), tg_va, scored_genes)
        sc_e2, _ = score_pearson(y_va_true, np.mean(e2_seeds, axis=0), tg_va, scored_genes)
        sc_e3, _ = score_pearson(y_va_true, np.mean(e3_seeds, axis=0), tg_va, scored_genes)
        sc_e4, _ = score_pearson(y_va_true, np.mean(e4_seeds, axis=0), tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_p_list.append(va_p)
        var_p_list.append(var_p)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"FitMoE4={sc_pf:.5f} (TTA={sc_pt:.5f}) | "
            f"E1={sc_e1:.5f} E2={sc_e2:.5f} E3={sc_e3:.5f} E4={sc_e4:.5f}",
            flush=True,
        )

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_p = np.vstack(oof_p_list)[order]
    var_p = np.concatenate(var_p_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    tg_oof = meta_oof["target_gene"].tolist()
    sc_p_all, pe_p = score_pearson(y_oof_true, oof_p, tg_oof, scored_genes)
    per_line_p = {
        ln: float(np.mean(pe_p[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }

    print(f"\n=== Step 27 Fitness-Aware 4-Expert MoE Complete ({time.time() - t0:.1f}s) ===")
    print(
        f"Step 27 (FitnessMoE4 + FullTestSrc + SWA + TTA, 60 nets): "
        f"{sc_p_all:.5f} | {per_line_p}"
    )

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step27_gpu_fitness_moe4_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_p.astype(np.float32),
        pred_var=var_p.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_fitness_moe4.json").write_text(
        json.dumps(
            {"step27_fitness_moe4_tta": {"mean_pearson": sc_p_all, "per_line": per_line_p}},
            indent=2,
        )
    )
    sub_df = pd.concat(
        [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_p_accum, columns=scored_genes)],
        axis=1,
    )
    sub_path = out_dir / "SUB-042_step27_gpu_fitness_moe4.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})")


if __name__ == "__main__":
    main()

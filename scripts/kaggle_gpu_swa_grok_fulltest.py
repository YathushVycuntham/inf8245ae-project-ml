"""Kaggle T4 GPU Trainer — Steps 19 & 20: SWA-Grokking-SelfDistill BioAug ResNets.

Upgrades both parsimonious neural pillars (Steps 17 & 18) with four empirically
verified ML paradoxes / principles (``+0.00872`` on 1-seed ``CrossLineAttn`` and
``0.65553`` 1-seed 3-model blend with Ridge on ``provided_val``):
  1. Strong Decoupled Weight Decay / Grokking (``wd=0.22`` Attn, ``wd=0.25`` Raw):
     shrinks parameter norm to force low-rank biological circuit generalization.
  2. Online Mean-Teacher Self-Distillation (``ep >= 50``):
     EMA teacher on the clean all-source view supervises the student on the
     subset-dropped view, weighted higher on noisy low-``n_cells`` / ``extra_line`` rows.
  3. Constant-LR Flat-Basin SWA (Izmailov et al., 2018):
     instead of collapsing ``lr -> 0`` into a sharp corner, holds an elevated
     constant LR in Phase 2 while averaging checkpoints across the flat basin.
  4. Jackknife Leave-One-Source-Out TTA:
     averages ``2x`` full-source view + leave-one-source-out views at inference,
     directly exploiting ``Source-Line Subset Dropout`` calibration.

Trains two complementary 10-fold Deep Ensembles on T4 GPU:
  - Model I (Step 19, 10 folds x 10 seeds x 175 ep = 100 SWA nets):
      ``SWA-Grok-Distill BioAug CrossLineAttnSubspace``
  - Model J (Step 20, 10 folds x 8 seeds x 185 ep = 80 SWA nets):
      ``SWA-Grok-Distill BioAug Raw-6546``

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
    for root in (Path("/kaggle/input"), Path("data/raw"), Path("/content/data")):
        if root.exists():
            for path in root.rglob("test.csv"):
                return path.parent
    raise FileNotFoundError("Could not locate test.csv under /kaggle/input, data/raw, or /content/data.")


def make_cross_line_folds(
    meta_df: pd.DataFrame,
    n_splits: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Exact replica of ``knockdown.cv.make_cross_line_folds`` for 1-to-1 OOF alignment."""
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


def row_zscore(mat: np.ndarray) -> np.ndarray:
    c = mat - np.mean(mat, axis=1, keepdims=True)
    return c / np.maximum(np.std(c, axis=1, keepdims=True), 1e-8)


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


def apply_line_subset_dropout(
    src_mask: torch.Tensor,
    p_row: float = 0.55,
    p_drop: float = 0.35,
) -> torch.Tensor:
    """Drop a random subset of observed source lines while always keeping >= 1."""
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


class PureAuxResNet(nn.Module):
    """Uncompressed Raw-6546 + TGPrior FiLM ResNet with 256-dim auxiliary SVD head."""

    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        hidden_dim: int = 768,
        bottleneck_dim: int = 384,
        dropout: float = 0.15,
        in_dropout: float = 0.55,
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

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.b2(self.b1(h, cond), cond)
        b = self.bottleneck(self.norm_out(h))
        return self.head_scored(b), self.head_aux(b)


class CrossLineAttnSubspaceResNet(nn.Module):
    """Target-Conditioned Cross-Attention over 6 source lines + u_line subspace head."""

    def __init__(
        self,
        line_feat_dim: int,
        base_in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        d_attn: int = 128,
        n_heads: int = 4,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
        in_dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads
        self.d_attn = d_attn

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

        self.in_drop = nn.Dropout(in_dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(base_in_dim + d_attn, hidden_dim),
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
        self,
        line_tokens: torch.Tensor,
        line_mask: torch.Tensor,
        x_base: torch.Tensor,
        tg_prior: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = line_tokens.shape[0]
        k = (self.k_proj(line_tokens) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(line_tokens).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([cond, tg_prior], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)

        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        mask_2d = line_mask.unsqueeze(-1)
        logits = logits.masked_fill(mask_2d < 0.5, -1e9)
        attn = torch.softmax(logits, dim=1)
        attn = attn * mask_2d
        attn = attn / attn.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ctx = (attn.unsqueeze(-1) * v).sum(dim=1).reshape(bsz, self.d_attn)
        ctx = self.attn_norm(ctx)

        h = self.in_proj(torch.cat([self.in_drop(x_base), ctx], dim=-1))
        h = self.b2(self.b1(h, cond), cond)
        b = self.bottleneck(self.norm_out(h))
        y_base = self.head_scored(b)
        c_delta = self.c_head(torch.cat([b, cond], dim=-1))
        return y_base + c_delta * u_lm, self.head_aux(b)


def fit_tg_and_tok_basis(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tg_rank: int = 64,
    tok_rank: int = 96,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit zero-leakage gene-readout SVD (64d), baseline z-matrix, and token SVD (96d)."""
    x_rn = np.zeros_like(x_imp, dtype=np.float64)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
    _, _, vt_tok = randomized_svd(x_rn_c, n_components=tok_rank, random_state=seed)

    # Column-side target-gene regulatory embedding (fold-safe)
    n_genes = x_imp.shape[1]
    _, s_g, vt_g = randomized_svd(x_rn_c, n_components=tg_rank, random_state=seed)
    v_gene = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)

    b_mat = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T  # (6546, 6)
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
    """Compute reference all-source weighted average (to fit fold SVD & scaling)."""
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
    """Pack per-source tensors enabling exact dynamic subset-dropout & Jackknife TTA."""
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


def predict_attn_jackknife(
    net: nn.Module,
    pack_t: list[torch.Tensor],
    agg_svd_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_full, p_tta) where p_tta averages 2x full + leave-one-source-out views."""
    net.eval()
    with torch.no_grad():
        xb, cd, tk, lm = agg_svd_fn(pack_t)
        p_full = row_zscore(
            net(tk, lm, xb, pack_t[10], cd, pack_t[11])[0].cpu().numpy().astype(np.float64)
        )
        sm_orig = pack_t[6]
        n_src_t = sm_orig.sum(dim=1)
        n_src_np = n_src_t.cpu().numpy()
        p_sum = 2.0 * p_full
        w_sum = np.full((len(p_full), 1), 2.0, dtype=np.float64)
        for s_drop in range(6):
            has_s_t = (sm_orig[:, s_drop] > 0.5) & (n_src_t >= 2.0)
            if not bool(has_s_t.any().item()):
                continue
            sm_d = sm_orig.clone()
            sm_d[has_s_t, s_drop] = 0.0
            slc = [sm_d if i == 6 else t for i, t in enumerate(pack_t)]
            xb_d, cd_d, tk_d, lm_d = agg_svd_fn(slc)
            p_d = row_zscore(
                net(tk_d, lm_d, xb_d, slc[10], cd_d, slc[11])[0].cpu().numpy().astype(np.float64)
            )
            has_s_np = has_s_t.cpu().numpy()
            w_d = np.where(has_s_np, 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
            p_sum += w_d * p_d
            w_sum += w_d
        p_tta = row_zscore(p_sum / w_sum)
    return p_full, p_tta


def predict_raw_jackknife(
    net: nn.Module,
    pack_t: list[torch.Tensor],
    agg_raw_fn,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (p_full, p_tta) for PureAuxResNet using leave-one-source-out Jackknife TTA."""
    net.eval()
    with torch.no_grad():
        xr, cd = agg_raw_fn(pack_t)
        p_full = row_zscore(net(xr, cd)[0].cpu().numpy().astype(np.float64))
        sm_orig = pack_t[6]
        n_src_t = sm_orig.sum(dim=1)
        n_src_np = n_src_t.cpu().numpy()
        p_sum = 2.0 * p_full
        w_sum = np.full((len(p_full), 1), 2.0, dtype=np.float64)
        for s_drop in range(6):
            has_s_t = (sm_orig[:, s_drop] > 0.5) & (n_src_t >= 2.0)
            if not bool(has_s_t.any().item()):
                continue
            sm_d = sm_orig.clone()
            sm_d[has_s_t, s_drop] = 0.0
            slc = [sm_d if i == 6 else t for i, t in enumerate(pack_t)]
            xr_d, cd_d = agg_raw_fn(slc)
            p_d = row_zscore(net(xr_d, cd_d)[0].cpu().numpy().astype(np.float64))
            has_s_np = has_s_t.cpu().numpy()
            w_d = np.where(has_s_np, 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
            p_sum += w_d * p_d
            w_sum += w_d
        p_tta = row_zscore(p_sum / w_sum)
    return p_full, p_tta


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Steps 19-20 SWA-Grok-Distill GPU Trainer | device={device} ===", flush=True)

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

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    # Full-train imputed matrix & by_gene_full for test-time source lookup ONLY (zero CV leakage)
    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    line_rows_full: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
    for r_i, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        s_ln, s_g = str(ln), str(g)
        line_rows_full[s_ln].append(r_i)
        by_gene_full.setdefault(s_g, {})[s_ln] = (r_i, float(nc))
    x_imp_full = np.where(np.isnan(x_all), 0.0, x_all).astype(np.float64)
    for ln, rows in line_rows_full.items():
        if not rows:
            continue
        sub = x_all[rows]
        cnt = np.sum(~np.isnan(sub), axis=0)
        col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            x_imp_full[rows] = np.where(nan_m, col_m[None, :], sub)
    line_rms_full = {
        ln: max(float(np.sqrt(np.mean(x_imp_full[rows] ** 2))), 1e-6)
        for ln, rows in line_rows_full.items()
        if rows
    }
    x_src_norm_full = np.zeros_like(x_imp_full, dtype=np.float32)
    for ln, rows in line_rows_full.items():
        if rows:
            x_src_norm_full[rows] = (x_imp_full[rows] / line_rms_full[ln]).astype(np.float32)
    t_x_src_full = torch.from_numpy(x_src_norm_full).to(device)

    n_splits = 10
    query_cols = ["line", "target_gene"]
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    val_idx_list, fold_id_list, k_scored_list = [], [], []
    oof_i_list, var_i_list, oof_j_list, var_j_list = [], [], [], []
    te_i_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
    te_j_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        # Build fold-safe lookup & imputation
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
            x_imp, line_rows, baseline_log, gene_to_col, tg_rank=64, tok_rank=96, seed=42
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
            test_df[query_cols], by_gene_full, x_imp_full, line_rms_full, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )

        tk_std = np.maximum(tr_pack[5].std(axis=(0, 1), keepdims=True), 1e-6)
        tr_t = [torch.from_numpy(a).to(device) for a in tr_pack]
        va_t = [torch.from_numpy(a).to(device) for a in va_pack]
        te_t = [torch.from_numpy(a).to(device) for a in te_pack]
        t_tk_std = torch.from_numpy(tk_std.astype(np.float32)).to(device)
        tr_t[5] = tr_t[5] / t_tk_std
        va_t[5] = va_t[5] / t_tk_std
        te_t[5] = te_t[5] / t_tk_std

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

        def agg_raw(pack_slice, x_src_tensor=None):
            _, _, sw, srel, sst, _, sm, sridx, loh, b3, tg, _ = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            raw_gather = (t_x_src if x_src_tensor is None else x_src_tensor)[sridx]
            raw_a = (w_eff.unsqueeze(-1) * raw_gather).sum(dim=1) / den
            raw_s = (raw_a - t_xm) / t_raw_std
            cd = torch.cat([loh, srel * sm, sst * sm, b3], dim=1)
            xr = torch.cat([raw_s, tg, cd], dim=1)
            return xr, cd

        def agg_raw_full(pack_slice):
            return agg_raw(pack_slice, x_src_tensor=t_x_src_full)

        # Targets + noise-aware self-distillation weights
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
        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        rel_w = nc / (nc + 30.0)
        is_ex = meta_use["extra_line"].to_numpy(dtype=bool)
        sw_f32 = np.where(is_ex, 0.35 * rel_w, rel_w).astype(np.float32)
        distill_w = np.where(is_ex, 0.35, 0.30 * (1.0 - rel_w) + 0.08).astype(np.float32)

        t_yt = torch.from_numpy(yt_f32).to(device)
        t_yn = torch.from_numpy(yn_f32).to(device)
        t_m = torch.from_numpy(mask_arr).to(device)
        t_w = torch.from_numpy(sw_f32).to(device)
        t_ya = torch.from_numpy(yaux_tr).to(device)
        t_dw = torch.from_numpy(distill_w).to(device)

        # Pathway-Neighbor Top-20 indices (within same target cell line)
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
            top_local = np.argpartition(-sim, kth=20, axis=1)[:, :20]
            knn_idx[pos] = pos[top_local]

        # Precompute clean training views for zero-overhead Mean-Teacher Self-Distillation
        xb_tr_clean, cd_tr_clean, tk_tr_clean, lm_tr_clean = agg_svd(tr_t)
        xr_tr_clean, _ = agg_raw(tr_t)

        n_rows = len(meta_use)
        batch_size = 256
        ep_attn = 175
        ep_raw = 185

        # --- Model I (Step 19): SWA-Grok-Distill CrossLineAttnSubspace (10 seeds x 175 ep) ---
        va_i_full_seeds, va_i_tta_seeds, te_i_tta_seeds = [], [], []
        for s_idx in range(10):
            seed = 42 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            net = CrossLineAttnSubspaceResNet(
                line_feat_dim=100,
                base_in_dim=160 + len(scored_genes) + 71 + 21,
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            ema_net = copy.deepcopy(net)
            swa_net = copy.deepcopy(net)
            swa_n = 0
            opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=0.22)

            for ep in range(1, ep_attn + 1):
                if ep <= 80:
                    lr_cur = 0.9e-3 + 0.5 * (2.0e-3 - 0.9e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 80.0)
                    )
                else:
                    lr_cur = 0.9e-3
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                use_kd = ep >= 50
                if use_kd:
                    ema_net.eval()
                    y_teach_chunks = []
                    with torch.no_grad():
                        for cs in range(0, n_rows, 2048):
                            ce = min(cs + 2048, n_rows)
                            y_teach_chunks.append(
                                ema_net(
                                    tk_tr_clean[cs:ce],
                                    lm_tr_clean[cs:ce],
                                    xb_tr_clean[cs:ce],
                                    tr_t[10][cs:ce],
                                    cd_tr_clean[cs:ce],
                                    tr_t[11][cs:ce],
                                )[0]
                            )
                    y_teach_all = torch.cat(y_teach_chunks, dim=0)

                net.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xb, cdb, tkb, lmb = agg_svd(slc)
                    tgb, ub = slc[10], slc[11]
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]
                    xb = xb + 0.12 * torch.randn_like(xb)
                    # Exp A5: calibrated mini-pseudobulk source noise on tokens
                    tkb = tkb + 0.10 * torch.randn_like(tkb) * lmb.unsqueeze(-1)
                    if use_kd:
                        y_teach = y_teach_all[idx]
                        dwb = t_dw[idx]
                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xb2, cdb2, tkb2, lmb2 = agg_svd(slc2)
                        xb = lam * xb + (1.0 - lam) * xb2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]
                        if use_kd:
                            y_teach = lam * y_teach + (1.0 - lam) * y_teach_all[j_g]
                            dwb = lam * dwb + (1.0 - lam) * t_dw[j_g]

                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net(tkb, lmb, xb, tgb, cdb, ub)
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    if use_kd:
                        loss = loss + 0.50 * masked_pearson_mse_loss(
                            out_sc, y_teach, y_teach, mb, wb * dwb, mse_weight=0.0
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    with torch.no_grad():
                        for pe, p in zip(ema_net.parameters(), net.parameters()):
                            pe.mul_(0.994).add_(p, alpha=0.006)

                if ep >= 85:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            p_va_f, p_va_t = predict_attn_jackknife(swa_net, va_t, agg_svd)
            _, p_te_t = predict_attn_jackknife(swa_net, te_t, agg_svd)
            va_i_full_seeds.append(p_va_f)
            va_i_tta_seeds.append(p_va_t)
            te_i_tta_seeds.append(p_te_t)

        va_i_stack = np.stack(va_i_tta_seeds, axis=0)
        va_i = np.mean(va_i_stack, axis=0)
        va_i_full = np.mean(np.stack(va_i_full_seeds, axis=0), axis=0)
        var_i = np.mean(np.var(va_i_stack, axis=0), axis=1)
        te_i = np.mean(np.stack(te_i_tta_seeds, axis=0), axis=0)

        # --- Model J (Step 20): SWA-Grok-Distill Raw-6546 (8 seeds x 185 ep) ---
        va_j_full_seeds, va_j_tta_seeds, te_j_tta_seeds = [], [], []
        for s_idx in range(8):
            seed = 5042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            net = PureAuxResNet(
                in_dim=xr_tr_clean.shape[1],
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
                hidden_dim=768,
                bottleneck_dim=384,
                dropout=0.15,
                in_dropout=0.55,
            ).to(device)
            ema_net = copy.deepcopy(net)
            swa_net = copy.deepcopy(net)
            swa_n = 0
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.25)

            for ep in range(1, ep_raw + 1):
                if ep <= 70:
                    lr_cur = 0.7e-3 + 0.5 * (1.5e-3 - 0.7e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 70.0)
                    )
                else:
                    lr_cur = 0.7e-3
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                use_kd = ep >= 50
                if use_kd:
                    ema_net.eval()
                    y_teach_chunks = []
                    with torch.no_grad():
                        for cs in range(0, n_rows, 2048):
                            ce = min(cs + 2048, n_rows)
                            y_teach_chunks.append(
                                ema_net(xr_tr_clean[cs:ce], cd_tr_clean[cs:ce])[0]
                            )
                    y_teach_all = torch.cat(y_teach_chunks, dim=0)

                net.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xr, cdb = agg_raw(slc)
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]
                    xr = xr + 0.10 * torch.randn_like(xr)
                    if use_kd:
                        y_teach = y_teach_all[idx]
                        dwb = t_dw[idx]
                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xr2, cdb2 = agg_raw(slc2)
                        xr = lam * xr + (1.0 - lam) * xr2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]
                        if use_kd:
                            y_teach = lam * y_teach + (1.0 - lam) * y_teach_all[j_g]
                            dwb = lam * dwb + (1.0 - lam) * t_dw[j_g]

                    # Exp A5: calibrated mini-pseudobulk source noise on Raw-6546 input
                    xr = xr + 0.14 * torch.randn_like(xr)
                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net(xr, cdb)
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    if use_kd:
                        loss = loss + 0.50 * masked_pearson_mse_loss(
                            out_sc, y_teach, y_teach, mb, wb * dwb, mse_weight=0.0
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    with torch.no_grad():
                        for pe, p in zip(ema_net.parameters(), net.parameters()):
                            pe.mul_(0.994).add_(p, alpha=0.006)

                if ep >= 75:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_net.parameters(), net.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            p_va_f, p_va_t = predict_raw_jackknife(swa_net, va_t, agg_raw)
            _, p_te_t = predict_raw_jackknife(swa_net, te_t, agg_raw_full)
            va_j_full_seeds.append(p_va_f)
            va_j_tta_seeds.append(p_va_t)
            te_j_tta_seeds.append(p_te_t)

        va_j_stack = np.stack(va_j_tta_seeds, axis=0)
        va_j = np.mean(va_j_stack, axis=0)
        va_j_full = np.mean(np.stack(va_j_full_seeds, axis=0), axis=0)
        var_j = np.mean(np.var(va_j_stack, axis=0), axis=1)
        te_j = np.mean(np.stack(te_j_tta_seeds, axis=0), axis=0)

        te_i_accum += te_i / n_splits
        te_j_accum += te_j / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_if, _ = score_pearson(y_va_true, va_i_full, tg_va, scored_genes)
        sc_it, _ = score_pearson(y_va_true, va_i, tg_va, scored_genes)
        sc_jf, _ = score_pearson(y_va_true, va_j_full, tg_va, scored_genes)
        sc_jt, _ = score_pearson(y_va_true, va_j, tg_va, scored_genes)
        sc_ij, _ = score_pearson(y_va_true, 0.58 * va_i + 0.42 * va_j, tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_i_list.append(va_i)
        var_i_list.append(var_i)
        oof_j_list.append(va_j)
        var_j_list.append(var_j)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"SWA-Attn={sc_if:.5f} (TTA={sc_it:.5f}) | "
            f"SWA-Raw={sc_jf:.5f} (TTA={sc_jt:.5f}) | 58/42={sc_ij:.5f}",
            flush=True,
        )

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_i = np.vstack(oof_i_list)[order]
    var_i = np.concatenate(var_i_list)[order]
    oof_j = np.vstack(oof_j_list)[order]
    var_j = np.concatenate(var_j_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    tg_oof = meta_oof["target_gene"].tolist()

    sc_i_all, pe_i = score_pearson(y_oof_true, oof_i, tg_oof, scored_genes)
    sc_j_all, pe_j = score_pearson(y_oof_true, oof_j, tg_oof, scored_genes)
    sc_ij_all, _ = score_pearson(y_oof_true, 0.58 * oof_i + 0.42 * oof_j, tg_oof, scored_genes)

    per_line_i = {
        ln: float(np.mean(pe_i[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }
    per_line_j = {
        ln: float(np.mean(pe_j[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }

    print(f"\n=== Steps 19-20 SWA-Grok-Distill 10-Fold OOF Complete ({time.time() - t0:.1f}s) ===")
    print(f"Model I (SWA-Grok-Distill Attn + TTA, 100 nets): {sc_i_all:.5f} | {per_line_i}")
    print(f"Model J (SWA-Grok-Distill Raw  + TTA,  80 nets): {sc_j_all:.5f} | {per_line_j}")
    print(f"58/42 2-NN Blend (I + J):                        {sc_ij_all:.5f}")

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step19b_gpu_swa_grok_attn_fulltest_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_i.astype(np.float32),
        pred_var=var_i.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    np.savez_compressed(
        out_dir / "step20b_gpu_swa_grok_raw6546_fulltest_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_j.astype(np.float32),
        pred_var=var_j.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_swa_grok_fulltest.json").write_text(
        json.dumps(
            {
                "model_i_swa_grok_attn_fulltest_tta": {"mean_pearson": sc_i_all, "per_line": per_line_i},
                "model_j_swa_grok_raw_fulltest_tta": {"mean_pearson": sc_j_all, "per_line": per_line_j},
                "blend_58_42": sc_ij_all,
            },
            indent=2,
        )
    )
    for fname, te_mat in [
        ("SUB-061_step19b_gpu_swa_grok_attn_fulltest.csv", te_i_accum),
        ("SUB-062_step20b_gpu_swa_grok_raw6546_fulltest.csv", te_j_accum),
    ]:
        sub_df = pd.concat(
            [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_mat, columns=scored_genes)],
            axis=1,
        )
        sub_df.to_csv(out_dir / fname, index=False)
        print(f"Saved {out_dir / fname} ({sub_df.shape})")


if __name__ == "__main__":
    main()

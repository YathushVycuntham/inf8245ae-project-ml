"""Kaggle GPU Trainer — Step 50: Direct 500-Gene AdaLN-Zero Self-Attention Transformer + Retrieval + EDA.

Truly orthogonal Level-1 architecture filling the last major inductive-bias gap in our 22-model pool:
  - BiDir-Perceiver (Step 45) compresses 500 genes through 32 global latents (no direct gene-gene attention).
  - FastGeneGraph (Step 46b) diffuses on a static co-expression adjacency matrix (cannot adapt per knockdown).
  - Step 50 runs **Direct 500x500 Multi-Head Self-Attention (F.scaled_dot_product_attention)** across all 500
    scored genes, modulated by **AdaLN-Zero** from the perturbation's cross-line attention + target gene
    embedding + Cédric's 5 EDA features + Complex-Sibling / Functional-Twin retrieval stats!

Anti-overfitting & high-leverage noise-seeking design:
  - Exact-LOO Pairwise Ridge + Complex-Sibling + Functional-Twin + 1D u_lm residual anchor (tight u_lm parity).
  - Fold-strict 16-d SVD gene identity embeddings + fold-strict column RMS / fraction-positive + baseline expr.
  - Loss: Masked Pearson + 0.20 * DEG-Weighted Masked Pearson (w_j = 1 + 0.35 * |y_j|) + 0.15 * Masked Huber.
  - Line-subset dropout + token Gaussian jitter + retrieval dropout + SWA + Jackknife TTA + 4 seeds/fold.

Strictly uses ONLY the 6 official competition files, exact cross_line_10fold parity.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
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
COARSE_STEMS: tuple[str, ...] = (
    "NDUF", "MRPL", "MRPS", "POLR", "SNRP", "EXOS", "HIST", "PSM", "MRP",
    "RPL", "RPS", "EIF", "SF3", "MED", "CCT", "COP", "NUP", "ATP", "UBA",
    "CDC", "DDX", "WDR", "GTF", "TAF", "TUB", "SMC", "RFC", "MCM", "ORC",
    "POLD", "POLE", "KIF", "DNAJ", "HSP", "PPP", "MAPK", "CDK", "BCL",
    "SLC", "ZNF", "TRIM", "USP", "RNF", "FBX", "KLHL", "ANAPC", "CSNK",
    "PRPF", "HNRNP", "SRSF", "LSM", "NOP", "UTP", "IMP", "XPO", "KPN",
    "RAN", "ARF", "RAB", "SEC", "VPS", "SNAP", "STX", "VAMP", "TIMM",
    "TOMM", "COX", "UQCR", "SDH", "ACSL",
)


def extract_symbol_keys(symbol: str) -> tuple[str, str, str]:
    s = str(symbol).upper().strip()
    m_fine = re.match(r"^([A-Z]{2,}[0-9][A-Z]?)[0-9A-Z]*$", s)
    k_fine = m_fine.group(1) if (m_fine and len(m_fine.group(1)) >= 3 and m_fine.group(1) != s) else ""
    k_root = re.sub(r"[0-9].*$", "", s)
    if len(k_root) < 3:
        k_root = ""
    k_coarse = ""
    for stem in COARSE_STEMS:
        if s.startswith(stem):
            k_coarse = stem
            break
    if not k_coarse and len(k_root) >= 4:
        k_coarse = k_root[:4]
    return k_fine, k_root, k_coarse


def find_data_dir() -> Path:
    for root in (Path("/modal_data"), Path("/kaggle/input"), Path("data/raw"), Path("/content/data")):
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


def row_zscore_np(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    xc = mat - mu
    sd = np.sqrt(np.mean(xc * xc, axis=1, keepdims=True))
    return np.where(sd > 1e-8, xc / np.maximum(sd, 1e-8), 0.0)


def soft_row_norm(mat: np.ndarray, power: float = 0.5) -> np.ndarray:
    x = np.nan_to_num(mat, nan=0.0)
    rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True))
    med = max(float(np.median(rms)), 1e-6)
    return x / np.maximum(rms, 0.25 * med) ** power


def score_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    g2p = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(target_genes), dtype=np.float64)
    for i, g in enumerate(target_genes):
        yt, yp = y_true[i], y_pred[i]
        m = ~np.isnan(yt)
        pos = g2p.get(str(g))
        if pos is not None:
            m[pos] = False
        tv, pv = yt[m], yp[m]
        tc, pc = tv - tv.mean(), pv - pv.mean()
        denom = float(np.linalg.norm(tc) * np.linalg.norm(pc))
        scores[i] = float(np.dot(tc, pc) / denom) if denom > 1e-12 else 0.0
    return float(np.mean(scores)), scores


def solve_dual_ridge_with_loo(
    x_src: np.ndarray,
    y_tgt: np.ndarray,
    weights: np.ndarray,
    alpha_grid: tuple[float, ...],
    genes: list[str],
    scored_genes: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w_sum = float(np.sum(weights))
    sqrt_w = np.sqrt(weights)
    x_mean = np.sum(weights[:, None] * x_src, axis=0) / w_sum
    nan_y = np.isnan(y_tgt)
    w_obs = np.where(nan_y, 0.0, weights[:, None])
    y_mean = np.sum(np.where(nan_y, 0.0, y_tgt) * w_obs, axis=0) / np.maximum(np.sum(w_obs, axis=0), 1e-12)
    y_imp = np.where(nan_y, y_mean[None, :], y_tgt)

    xw = sqrt_w[:, None] * (x_src - x_mean[None, :])
    yw = sqrt_w[:, None] * (y_imp - y_mean[None, :])
    gram = xw @ xw.T
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    uty = evecs.T @ yw
    evecs_sq = evecs * evecs

    best_score, best_alpha = -1e9, alpha_grid[0]
    best_loo = np.zeros_like(y_imp)
    best_dual = np.zeros_like(y_imp)
    for alpha in alpha_grid:
        inv_e = 1.0 / (evals + alpha)
        c_mat = evecs @ (inv_e[:, None] * uty)
        h_diag = evecs_sq @ (evals * inv_e)
        denom = np.maximum(1.0 - h_diag, 1e-4)
        pred_loo = y_imp - (alpha * c_mat) / (sqrt_w[:, None] * denom[:, None])
        sc, _ = score_pearson(y_tgt, pred_loo, genes, scored_genes)
        if sc > best_score:
            best_score, best_alpha, best_loo, best_dual = sc, alpha, pred_loo, c_mat

    if np.any(nan_y):
        y_em = np.where(nan_y, best_loo, y_tgt)
        y_mean = np.sum(weights[:, None] * y_em, axis=0) / w_sum
        yw_em = sqrt_w[:, None] * (y_em - y_mean[None, :])
        inv_e = 1.0 / (evals + best_alpha)
        best_dual = evecs @ (inv_e[:, None] * (evecs.T @ yw_em))

    w_primal = xw.T @ best_dual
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
            x_s = x_imp_tr[s_rows]
            y_t = x_tr[t_rows][:, scored_col_idx].astype(np.float64)
            wp, bp, best_loo = solve_dual_ridge_with_loo(
                x_s, y_t, np.asarray(w_list, dtype=np.float64), alpha_grid, genes_p, scored_genes
            )
            pair_wb[(s_line, t_line)] = (wp, bp)
            loo_z = row_zscore_np(best_loo)
            for idx_p, g in enumerate(genes_p):
                loo_lookup[(s_line, t_line, g)] = loo_z[idx_p].astype(np.float32)

    def pack_ridge(mdf, bg, x_src_mat, is_train):
        out = np.zeros((len(mdf), 6, n_sc), dtype=np.float32)
        for i, (t_line, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
            t_ln, sg_i = str(t_line), str(g)
            recs = bg.get(sg_i)
            if not recs:
                continue
            for s_ln, (sr, _) in recs.items():
                if s_ln == t_ln:
                    continue
                if is_train and (s_ln, t_ln, sg_i) in loo_lookup:
                    out[i, a2i[s_ln]] = loo_lookup[(s_ln, t_ln, sg_i)]
                elif (s_ln, t_ln) in pair_wb:
                    wp, bp = pair_wb[(s_ln, t_ln)]
                    pred = x_src_mat[sr] @ wp + bp
                    pc = pred - float(np.mean(pred))
                    out[i, a2i[s_ln]] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)
        return out

    return (
        pack_ridge(meta_use, by_gene_tr, x_imp_tr, True),
        pack_ridge(meta_va, by_gene_tr, x_imp_tr, False),
        pack_ridge(meta_te, by_gene_full, x_imp_full, False),
    )


def build_complex_and_whitened_twins(
    meta_q: pd.DataFrame,
    by_gene_src: dict[str, dict[str, tuple[int, float]]],
    x_orth_src: np.ndarray,
    meta_bank: pd.DataFrame,
    y500_bank_z: np.ndarray,
    x_orth_bank: np.ndarray,
    by_gene_bank: dict[str, dict[str, tuple[int, float]]],
    top_k: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_sc = y500_bank_z.shape[1]
    bank_by_line = {}
    for ln in ALL_LINES:
        rows = np.where(meta_bank["line"].to_numpy() == ln)[0]
        if len(rows) == 0:
            continue
        g_b = meta_bank.iloc[rows]["target_gene"].astype(str).tolist()
        s_b = meta_bank.iloc[rows]["target_symbol"].astype(str).tolist()
        ks = [extract_symbol_keys(s) for s in s_b]
        kf = np.array([k[0] for k in ks])
        kr = np.array([k[1] for k in ks])
        kc = np.array([k[2] for k in ks])
        nc = meta_bank.iloc[rows]["n_cells"].to_numpy(dtype=np.float64)
        w_b = nc / (nc + 30.0)
        o_b = np.zeros((len(rows), x_orth_bank.shape[1]), dtype=np.float32)
        for idx_l, g_str in enumerate(g_b):
            acc = np.zeros(x_orth_bank.shape[1], dtype=np.float64)
            ws = 0.0
            for s_ln, (sr, s_nc) in by_gene_bank.get(g_str, {}).items():
                if s_ln == ln:
                    continue
                sw = float(s_nc) / (float(s_nc) + 30.0)
                acc += sw * x_orth_bank[sr]
                ws += sw
            if ws > 0:
                acc /= ws
                nrm = float(np.linalg.norm(acc))
                if nrm > 1e-8:
                    o_b[idx_l] = (acc / nrm).astype(np.float32)
        bank_by_line[ln] = (rows, g_b, kf, kr, kc, w_b, o_b)

    n_q = len(meta_q)
    y_cpx = np.zeros((n_q, n_sc), dtype=np.float32)
    y_tw = np.zeros((n_q, n_sc), dtype=np.float32)
    ret_stats = np.zeros((n_q, 6), dtype=np.float32)

    for i, (tl, g, sym) in enumerate(zip(meta_q["line"], meta_q["target_gene"], meta_q["target_symbol"])):
        t_ln, g_str = str(tl), str(g)
        if t_ln not in bank_by_line:
            continue
        b_rows, b_g, b_kf, b_kr, b_kc, b_w, b_ob = bank_by_line[t_ln]
        not_self = np.array([bg_s != g_str for bg_s in b_g], dtype=bool)

        q_orth = np.zeros(x_orth_src.shape[1], dtype=np.float64)
        ws = 0.0
        for s_ln, (sr, s_nc) in by_gene_src.get(g_str, {}).items():
            if s_ln == t_ln:
                continue
            sw = float(s_nc) / (float(s_nc) + 30.0)
            q_orth += sw * x_orth_src[sr]
            ws += sw
        qn = float(np.linalg.norm(q_orth))
        q_u = (q_orth / qn).astype(np.float32) if qn > 1e-8 else None
        osims = (b_ob @ q_u).astype(np.float64) if q_u is not None else np.zeros(len(b_rows), dtype=np.float64)
        osims[~not_self] = -2.0

        qf, qr, qc = extract_symbol_keys(str(sym))
        sib_w = np.zeros(len(b_rows), dtype=np.float64)
        if qf:
            sib_w += 3.0 * (b_kf == qf)
        if qr:
            sib_w += 2.0 * (b_kr == qr)
        if qc:
            sib_w += 1.0 * (b_kc == qc)
        sib_w[~not_self] = 0.0
        has_sib = sib_w > 0
        if np.any(has_sib):
            idx_s = np.where(has_sib)[0]
            s_gate = np.maximum(osims[idx_s] + 0.15, 0.05)
            wt = sib_w[idx_s] * b_w[idx_s] * s_gate
            wt_sum = float(wt.sum())
            if wt_sum > 1e-12:
                wt /= wt_sum
                vc = wt @ y500_bank_z[b_rows[idx_s]]
                vcc = vc - float(vc.mean())
                y_cpx[i] = (vcc / max(float(np.std(vcc)), 1e-8)).astype(np.float32)
                ret_stats[i, 0] = 1.0
                ret_stats[i, 1] = math.log1p(float(len(idx_s))) / 4.0
                ret_stats[i, 2] = float(np.sum(wt * np.maximum(osims[idx_s], 0.0)))

        if q_u is not None:
            k_eff = min(top_k, len(osims))
            ti = np.argpartition(-osims, k_eff - 1)[:k_eff]
            ti = ti[np.argsort(-osims[ti])]
            ts = osims[ti]
            val = ts > 0.04
            if np.any(val):
                vi, vs = ti[val], ts[val]
                wt = np.exp(10.0 * (vs - float(vs[0]))) * b_w[vi] * np.maximum(vs, 0.0)
                wt /= max(float(wt.sum()), 1e-12)
                vt = wt @ y500_bank_z[b_rows[vi]]
                vtc = vt - float(vt.mean())
                y_tw[i] = (vtc / max(float(np.std(vtc)), 1e-8)).astype(np.float32)
                ret_stats[i, 3] = float(vs[0])
                ret_stats[i, 4] = float(np.mean(vs[: min(5, len(vs))]))
                ret_stats[i, 5] = (1.0 / max(float(np.sum(wt * wt)), 1e-6)) / float(top_k)

    return y_cpx, y_tw, ret_stats


class AdaLNZeroGeneAttnBlock(nn.Module):
    """Direct 500x500 Multi-Head Self-Attention + FFN modulated by perturbation context via AdaLN-Zero."""

    def __init__(self, d_gene: int, cond_dim: int, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_gene = d_gene
        self.n_heads = n_heads
        self.head_dim = d_gene // n_heads
        self.norm1 = nn.LayerNorm(d_gene, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_gene, elementwise_affine=False)
        self.qkv = nn.Linear(d_gene, 3 * d_gene)
        self.proj = nn.Linear(d_gene, d_gene)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_gene, d_gene * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_gene * 3, d_gene),
            nn.Dropout(dropout),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * d_gene))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # x: [B, 500, d_gene], c: [B, cond_dim]
        bsz, n_g, d = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1) + sh1
        qkv = self.qkv(h).view(bsz, n_g, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        attn = attn.transpose(1, 2).contiguous().view(bsz, n_g, d)
        x = x + g1 * self.drop(self.proj(attn))
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.mlp(h2)
        return x


class Gene500TransformerNet(nn.Module):
    """Cross-Line Perturbation Encoder + Direct 500x500 AdaLN-Zero Gene-Token Transformer + Residual Skip."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        cond_dim: int,
        gene_feat_dim: int,
        n_scored: int = 500,
        d_ctx: int = 256,
        d_gene: int = 64,
        n_ctx_heads: int = 8,
        n_gene_heads: int = 4,
        n_gene_layers: int = 2,
        dropout: float = 0.16,
    ) -> None:
        super().__init__()
        self.src_proj = nn.Sequential(nn.Linear(tok_dim, d_ctx), nn.LayerNorm(d_ctx), nn.SiLU())
        self.src_line_emb = nn.Parameter(torch.randn(1, 6, d_ctx) * 0.02)
        self.q_proj = nn.Sequential(nn.Linear(tg_dim + cond_dim + 6, d_ctx), nn.LayerNorm(d_ctx), nn.SiLU())
        self.enc1 = nn.TransformerEncoderLayer(
            d_model=d_ctx, nhead=n_ctx_heads, dim_feedforward=d_ctx * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc2 = nn.TransformerEncoderLayer(
            d_model=d_ctx, nhead=n_ctx_heads, dim_feedforward=d_ctx * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )

        self.gene_in = nn.Sequential(
            nn.Linear(gene_feat_dim, d_gene),
            nn.LayerNorm(d_gene),
            nn.GELU(),
        )
        self.gene_pos = nn.Parameter(torch.randn(1, n_scored, d_gene) * 0.02)
        self.gene_blocks = nn.ModuleList([
            AdaLNZeroGeneAttnBlock(d_gene, d_ctx, n_heads=n_gene_heads, dropout=dropout)
            for _ in range(n_gene_layers)
        ])
        self.gene_norm = nn.LayerNorm(d_gene)
        self.gene_head = nn.Linear(d_gene, 1)
        nn.init.zeros_(self.gene_head.weight)
        nn.init.zeros_(self.gene_head.bias)

        # Anchor residual skip (proven sharp u_lm parity)
        self.ridge_gate = nn.Linear(d_ctx, 6)
        self.raw_gate = nn.Linear(d_ctx, 6)
        self.skip_gate = nn.Sequential(nn.Linear(d_ctx, 64), nn.SiLU(), nn.Linear(64, 5))
        self.ulm_head = nn.Linear(d_ctx, 1)
        nn.init.zeros_(self.ulm_head.weight)
        nn.init.zeros_(self.ulm_head.bias)

    def forward(
        self,
        src_tok: torch.Tensor,
        src_raw5: torch.Tensor,
        src_ridge: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        ret_stats: torch.Tensor,
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        u_lm: torch.Tensor,
        gene_static: torch.Tensor,  # [500, 18]: 16-d SVD + col_rms + col_fpos
        gene_base_t: torch.Tensor,  # [B, 500]
        gene_base_m: torch.Tensor,  # [500]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_g = u_lm.shape
        q = self.q_proj(torch.cat([tg_feat, base_cond, ret_stats], dim=-1)).unsqueeze(1)
        s = self.src_proj(src_tok) + self.src_line_emb
        tokens = torch.cat([q, s], dim=1)
        kpm = torch.cat([torch.zeros((bsz, 1), dtype=torch.bool, device=src_mask.device), src_mask < 0.5], dim=1)
        h = self.enc2(self.enc1(tokens, src_key_padding_mask=kpm), src_key_padding_mask=kpm)
        w = (src_w * src_mask).unsqueeze(-1)
        s_pool = (h[:, 1:] * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-6)
        ctx = h[:, 0] + 0.5 * s_pool

        pad = src_mask < 0.5
        lr = (self.ridge_gate(ctx) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad, -1e4)
        wr = torch.softmax(lr, dim=-1) * src_mask
        wr = wr / wr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_ridge = (wr.unsqueeze(-1) * src_ridge).sum(dim=1)

        lx = (self.raw_gate(ctx) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad, -1e4)
        wx = torch.softmax(lx, dim=-1) * src_mask
        wx = wx / wx.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_raw = (wx.unsqueeze(-1) * src_raw5).sum(dim=1)

        # Weighted std across available ridge lines per gene (epistemic disagreement per gene!)
        diff_r = (src_ridge - p_ridge.unsqueeze(1)) * src_mask.unsqueeze(-1)
        r_var = (wr.unsqueeze(-1) * diff_r * diff_r).sum(dim=1)
        r_std = torch.sqrt(r_var.clamp(min=1e-8))

        # Assemble per-gene tokens [B, 500, 37]
        s_raw_m = (src_raw5 * src_mask.unsqueeze(-1)).transpose(1, 2)     # [B, 500, 6]
        s_rdg_m = (src_ridge * src_mask.unsqueeze(-1)).transpose(1, 2)    # [B, 500, 6]
        gs_exp = gene_static.unsqueeze(0).expand(bsz, -1, -1)             # [B, 500, 18]
        gbm_exp = gene_base_m.view(1, n_g, 1).expand(bsz, -1, -1)         # [B, 500, 1]
        g_tok = torch.cat([
            s_raw_m,
            s_rdg_m,
            p_ridge.unsqueeze(-1),
            r_std.unsqueeze(-1),
            y_cpx.unsqueeze(-1),
            y_tw.unsqueeze(-1),
            (u_lm * math.sqrt(float(n_g))).unsqueeze(-1),
            gene_base_t.unsqueeze(-1),
            gbm_exp,
            gs_exp,
        ], dim=-1)

        x = self.gene_in(g_tok) + self.gene_pos
        for blk in self.gene_blocks:
            x = blk(x, ctx)
        delta = self.gene_head(self.gene_norm(x)).squeeze(-1)

        g = F.softplus(self.skip_gate(ctx))
        ulm_shift = 0.25 * torch.tanh(self.ulm_head(ctx)) * u_lm * math.sqrt(float(n_g))
        pred = (
            (1.0 + g[:, 0:1]) * p_ridge
            + 0.25 * g[:, 1:2] * p_raw
            + 0.45 * g[:, 2:3] * y_cpx
            + 0.35 * g[:, 3:4] * y_tw
            + g[:, 4:5] * delta
            + ulm_shift
        )
        return pred, delta


def apply_line_subset_dropout(src_mask: torch.Tensor, p_row: float = 0.55, p_drop: float = 0.35) -> torch.Tensor:
    out = src_mask.clone()
    k = out.sum(dim=1)
    can = (k >= 2.0) & (torch.rand(len(out), device=out.device) < p_row)
    if not torch.any(can):
        return out
    keep = (torch.rand_like(out) >= p_drop).to(out.dtype)
    cand = out * keep
    empty = cand.sum(dim=1) < 0.5
    cand = torch.where(empty.unsqueeze(1), out, cand)
    return torch.where(can.unsqueeze(1), cand, out)


def noise_seeking_pearson_loss(
    pred: torch.Tensor,
    y_norm: torch.Tensor,
    y_mask: torch.Tensor,
    weights: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (pred * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (pred - pm) * y_mask
    pn = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r = (pn * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    loss_p = (weights * (1.0 - r)).sum() / weights.sum().clamp(min=1e-6)

    # DEG-weighted Pearson: amplifies extreme high-leverage responding genes without MSE outlier blowup
    w_deg = y_mask * (1.0 + 0.35 * y_norm.abs().clamp(max=4.0))
    w_deg_sum = w_deg.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm_d = (pred * w_deg).sum(dim=1, keepdim=True) / w_deg_sum
    ym_d = (y_norm * w_deg).sum(dim=1, keepdim=True) / w_deg_sum
    pc_d = (pred - pm_d) * torch.sqrt(w_deg)
    yc_d = (y_norm - ym_d) * torch.sqrt(w_deg)
    r_deg = (pc_d * yc_d).sum(dim=1) / (
        torch.sqrt((pc_d * pc_d).sum(dim=1) * (yc_d * yc_d).sum(dim=1) + 1e-8)
    )
    loss_deg = (weights * (1.0 - r_deg)).sum() / weights.sum().clamp(min=1e-6)

    loss_h = (
        weights * (F.huber_loss(pn, y_norm, reduction="none", delta=1.0) * y_mask).sum(dim=1) / cnt.squeeze(1)
    ).sum() / weights.sum().clamp(min=1e-6)
    loss_reg = 0.015 * (delta * delta).mean()
    return loss_p + 0.20 * loss_deg + 0.15 * loss_h + loss_reg


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    print(f"=== Step 50: Direct 500-Gene AdaLN-Zero Self-Attention Transformer + Retrieval + EDA | device={device} ===", flush=True)

    data_dir = find_data_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=1)
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")
    base_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")

    gene_cols = [c for c in train_df.columns if c not in META_COLS]
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    g2c = {g: i for i, g in enumerate(gene_cols)}
    sg2i = {g: i for i, g in enumerate(scored_genes)}
    scored_col_idx = np.array([g2c[g] for g in scored_genes], dtype=np.int64)
    n_sc = len(scored_genes)

    meta_df = train_df[list(META_COLS)].copy().reset_index(drop=True)
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32)
    del train_df

    baseline_log = {
        ln: np.nan_to_num(np.log1p(np.maximum(base_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
        for ln in ALL_LINES
    }
    b_mat_all = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    b500_by_line = {ln: (baseline_log[ln][scored_col_idx] / 5.0).astype(np.float32) for ln in ALL_LINES}
    b500_mean = (np.mean(b_mat_all[scored_col_idx], axis=1) / 5.0).astype(np.float32)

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
        cnt = np.sum(~np.isnan(sub), axis=0)
        cm = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            sub[nan_m] = np.take(cm, np.where(nan_m)[1])
            x_imp_full[rows] = sub
        line_rms_full[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)
    x_src_norm_full = np.zeros_like(x_imp_full, dtype=np.float64)
    for ln in ALL_LINES:
        rows = np.where(meta_df["line"].to_numpy() == ln)[0]
        x_src_norm_full[rows] = x_imp_full[rows] / line_rms_full[ln]
    y500_full_z = row_zscore_np(x_imp_full[:, scored_col_idx])

    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for idx_r, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    n_splits, n_seeds, n_epochs, swa_start, batch_size = 10, 4, 65, 44, 64
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step50_gene500_transformer"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    val_idx_list, fold_id_list, k_scored_list, oof_list, var_list = [], [], [], [], []
    te_accum = np.zeros((len(test_df), n_sc), dtype=np.float64)
    t_gbm = torch.from_numpy(b500_mean).to(device)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        ckpt_path = ckpt_dir / f"fold_{fold_id:02d}.npz"
        if ckpt_path.exists():
            ck = np.load(ckpt_path)
            val_idx_list.append(ck["val_idx"])
            fold_id_list.append(ck["fold_ids"])
            k_scored_list.append(ck["k_scored"])
            oof_list.append(ck["va_ens"])
            var_list.append(ck["var_va"])
            te_accum += ck["te_fold"].astype(np.float64) / n_splits
            print(f"Fold {fold_id:02d}: resumed from checkpoint", flush=True)
            continue

        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        x_imp_tr = x_tr.astype(np.float64).copy()
        line_rows_tr: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
        line_rms_tr: dict[str, float] = {}
        for ln in ALL_LINES:
            rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
            line_rows_tr[ln] = rows.tolist()
            sub = x_imp_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            cm = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                sub[nan_m] = np.take(cm, np.where(nan_m)[1])
                x_imp_tr[rows] = sub
            line_rms_tr[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)
        x_src_norm_tr = np.zeros_like(x_imp_tr, dtype=np.float64)
        for ln, rows in line_rows_tr.items():
            if rows:
                x_src_norm_tr[rows] = x_imp_tr[rows] / line_rms_tr[ln]
        y500_tr_z = row_zscore_np(x_imp_tr[:, scored_col_idx])

        by_gene_tr: dict[str, dict[str, tuple[int, float]]] = {}
        for idx_r, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene_tr.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))
        has_src_tr = np.array(
            [any(s != str(ln) for s in by_gene_tr.get(str(g), {})) for ln, g in zip(meta_tr["line"], meta_tr["target_gene"])],
            dtype=bool,
        )
        use_pos = np.where(has_src_tr)[0]
        meta_use = meta_tr.iloc[use_pos].reset_index(drop=True)

        x_rn = np.zeros_like(x_imp_tr, dtype=np.float64)
        for ln, rows in line_rows_tr.items():
            if rows:
                x_rn[rows] = soft_row_norm(x_imp_tr[rows], 0.5)
        x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
        _, s_t, vt_tok = randomized_svd(x_rn_c, n_components=96, random_state=42 + fold_id)
        _, s_g5, vt_g5 = randomized_svd(y500_tr_z, n_components=16, random_state=73 + fold_id)

        # Fold-strict 500-gene static identity features: 16-d SVD + col_rms + col_fpos
        g5_emb = vt_g5.T * np.sqrt(np.maximum(s_g5, 1e-8))[None, :]
        g5_emb = g5_emb / np.maximum(np.std(g5_emb, axis=0, keepdims=True), 1e-6)
        col_rms = np.sqrt(np.mean(y500_tr_z * y500_tr_z, axis=0))
        col_rms = (col_rms - col_rms.mean()) / max(col_rms.std(), 1e-6)
        col_fpos = np.mean(y500_tr_z > 0.0, axis=0)
        col_fpos = (col_fpos - col_fpos.mean()) / max(col_fpos.std(), 1e-6)
        gene_static_np = np.hstack([g5_emb, col_rms[:, None], col_fpos[:, None]]).astype(np.float32)

        v_gene = vt_tok[:64].T * np.sqrt(np.maximum(s_t[:64], 1e-8))[None, :]
        v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)
        b_z = (b_mat_all - b_mat_all.mean(axis=0, keepdims=True)) / np.maximum(b_mat_all.std(axis=0, keepdims=True), 1e-6)
        tg_emb = np.hstack([v_gene, b_z, np.ones((len(gene_cols), 1), dtype=np.float64)]).astype(np.float32)
        x_mean_tr = np.mean(x_src_norm_tr, axis=0, keepdims=True)

        # rank-8 orthogonal whitened representations
        b6546 = np.zeros((len(ALL_LINES), 8, len(gene_cols)), dtype=np.float32)
        for li, ln in enumerate(ALL_LINES):
            rows = line_rows_tr[ln]
            u0 = u_lm_6546[ln].astype(np.float64)
            bl = [u0]
            if len(rows) >= 12:
                y6 = row_zscore_np(x_src_norm_tr[rows])
                y6r = y6 - (y6 @ u0)[:, None] * u0[None, :]
                _, _, vt6 = randomized_svd(y6r, n_components=7, random_state=120 + fold_id + li)
                for j in range(vt6.shape[0]):
                    v = vt6[j].astype(np.float64)
                    v -= float(v.mean())
                    for b in bl:
                        v -= float(np.dot(v, b)) * b
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        bl.append(v / nrm)
            for j, b in enumerate(bl[:8]):
                b6546[li, j] = b.astype(np.float32)

        def _whiten(x_mat: np.ndarray, mdf: pd.DataFrame) -> np.ndarray:
            out = np.zeros_like(x_mat, dtype=np.float32)
            for li, ln in enumerate(ALL_LINES):
                rows = np.where(mdf["line"].to_numpy() == ln)[0]
                if len(rows) == 0:
                    continue
                sub = row_zscore_np(x_mat[rows])
                u6 = b6546[li].astype(np.float64)
                res = sub - (sub @ u6.T) @ u6
                out[rows] = (res / np.maximum(np.linalg.norm(res, axis=1, keepdims=True), 1e-8)).astype(np.float32)
            return out

        x_orth_tr = _whiten(x_src_norm_tr, meta_tr)
        x_orth_full = _whiten(x_src_norm_full, meta_df)

        ycpx_tr, ytw_tr, rstat_tr = build_complex_and_whitened_twins(
            meta_use, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr
        )
        ycpx_va, ytw_va, rstat_va = build_complex_and_whitened_twins(
            meta_va, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr
        )
        ycpx_te, ytw_te, rstat_te = build_complex_and_whitened_twins(
            test_df, by_gene_full, x_orth_full, meta_df, y500_full_z, x_orth_full, by_gene_full
        )

        ridge_tr, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )

        def build_pack(mdf, bg, x_imp_m, lrms):
            n_r = len(mdf)
            src_tok = np.zeros((n_r, 6, 101), dtype=np.float32)
            src_raw5 = np.zeros((n_r, 6, n_sc), dtype=np.float32)
            src_mask = np.zeros((n_r, 6), dtype=np.float32)
            src_w = np.zeros((n_r, 6), dtype=np.float32)
            tg_f = np.zeros((n_r, tg_emb.shape[1]), dtype=np.float32)
            line_oh = np.zeros((n_r, 6), dtype=np.float32)
            base_f = np.zeros((n_r, 5), dtype=np.float32)
            eda_f = np.zeros((n_r, 5), dtype=np.float32)
            u_lm = np.zeros((n_r, n_sc), dtype=np.float32)
            g_bt = np.zeros((n_r, n_sc), dtype=np.float32)
            xm_flat = x_mean_tr.ravel()

            for i, (tl, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
                t_ln, sg_i = str(tl), str(g)
                line_oh[i, a2i[t_ln]] = 1.0
                u_lm[i] = u_lm_500[t_ln].astype(np.float32)
                g_bt[i] = b500_by_line[t_ln]
                col = g2c.get(sg_i)
                eda_f[i, 4] = 1.0 if col is not None else 0.0
                b_t = float(baseline_log[t_ln][col]) if col is not None else 0.0
                b_m = float(np.mean(b_mat_all[col])) if col is not None else 0.0
                if col is not None:
                    tg_f[i] = tg_emb[col]
                else:
                    tg_f[i, -1] = 0.0
                b_srcs, v5_list = [], []
                for s_ln, (sr, nc) in bg.get(sg_i, {}).items():
                    if s_ln == t_ln:
                        continue
                    si = a2i[s_ln]
                    w = float(nc) / (float(nc) + 30.0)
                    vn = x_imp_m[sr] / lrms[s_ln]
                    v5 = vn[scored_col_idx]
                    v5_list.append(v5)
                    v5c = v5 - float(v5.mean())
                    src_raw5[i, si] = (v5c / max(float(np.std(v5c)), 1e-8)).astype(np.float32)
                    bs = float(baseline_log[s_ln][col]) if col is not None else 0.0
                    b_srcs.append(bs)
                    src_tok[i, si, :96] = ((vn - xm_flat) @ vt_tok.T).astype(np.float32)
                    src_tok[i, si, 96:] = (
                        math.log1p(float(nc)) / 7.0,
                        math.log1p(float(np.sqrt(np.mean(vn * vn)))),
                        float(np.dot(vn, u_lm_6546[s_ln])),
                        w,
                        bs / 5.0,
                    )
                    src_mask[i, si] = 1.0
                    src_w[i, si] = w
                if v5_list:
                    sm_arr = np.stack(v5_list, axis=0)
                    eda_f[i, 2] = float(np.mean(sm_arr))
                    eda_f[i, 3] = float(np.mean(sm_arr > 0.0))
                    if len(v5_list) >= 2:
                        mc = sm_arr - sm_arr.mean(axis=1, keepdims=True)
                        mu = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
                        cm = mu @ mu.T
                        vals = cm[np.triu_indices(len(v5_list), k=1)]
                        eda_f[i, 0] = float(vals.mean())
                        eda_f[i, 1] = float(vals.min())
                bsm = float(np.mean(b_srcs)) if b_srcs else b_m
                bsx = float(np.max(b_srcs)) if b_srcs else b_m
                base_f[i] = (b_t / 5.0, b_m / 5.0, (b_t - b_m) / 5.0, (b_t - bsm) / 5.0, bsx / 5.0)

            k_obs = src_mask.sum(axis=1, keepdims=True)
            mlnc = (src_tok[:, :, 96] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
            mrms = (src_tok[:, :, 97] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
            cond = np.hstack([line_oh, base_f, src_mask, k_obs / 5.0, mlnc, mrms, eda_f]).astype(np.float32)
            return {
                "src_tok": src_tok, "src_raw5": src_raw5, "src_mask": src_mask,
                "src_w": src_w, "tg_feat": tg_f, "base_cond": cond, "u_lm": u_lm, "g_bt": g_bt,
            }

        pk_tr = build_pack(meta_use, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_va = build_pack(meta_va, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_te = build_pack(test_df, by_gene_full, x_imp_full, line_rms_full)

        tk_std = np.maximum(pk_tr["src_tok"][:, :, :96].std(axis=(0, 1), keepdims=True), 1e-6)
        for pk in (pk_tr, pk_va, pk_te):
            pk["src_tok"][:, :, :96] = pk["src_tok"][:, :, :96] / tk_std

        y_raw = x_tr[use_pos][:, scored_col_idx].astype(np.float64)
        y_mask_tr = ~np.isnan(y_raw)
        for ii, gg in enumerate(meta_use["target_gene"]):
            si = sg2i.get(str(gg))
            if si is not None:
                y_mask_tr[ii, si] = False
        y_tr_zero = np.where(y_mask_tr, y_raw, 0.0).astype(np.float32)
        y_tr_norm = np.zeros_like(y_tr_zero)
        for ii in range(len(y_tr_zero)):
            m = y_mask_tr[ii]
            if m.sum() >= 2:
                v = y_tr_zero[ii, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    y_tr_norm[ii, m] = vc / sd

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)
        n_use = len(meta_use)

        t_stok = torch.from_numpy(pk_tr["src_tok"]).to(device)
        t_sraw = torch.from_numpy(pk_tr["src_raw5"]).to(device)
        t_sridge = torch.from_numpy(ridge_tr).to(device)
        t_smask = torch.from_numpy(pk_tr["src_mask"]).to(device)
        t_sw = torch.from_numpy(pk_tr["src_w"]).to(device)
        t_tgf = torch.from_numpy(pk_tr["tg_feat"]).to(device)
        t_cond = torch.from_numpy(pk_tr["base_cond"]).to(device)
        t_ulm = torch.from_numpy(pk_tr["u_lm"]).to(device)
        t_gbt = torch.from_numpy(pk_tr["g_bt"]).to(device)
        t_rstat = torch.from_numpy(rstat_tr).to(device)
        t_ycpx = torch.from_numpy(ycpx_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w = torch.from_numpy(w_tr).to(device)
        t_gstat = torch.from_numpy(gene_static_np).to(device)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, ycpx_a, ytw_a, rstat_a):
            net.eval()
            n_q = len(r_arr)

            def _run(idx_a, m_over):
                outs = []
                for st in range(0, len(idx_a), 128):
                    sub = idx_a[st : st + 128]
                    sm_t = torch.from_numpy(m_over[st : st + 128]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, _ = net(
                            torch.from_numpy(pk["src_tok"][sub]).to(device),
                            torch.from_numpy(pk["src_raw5"][sub]).to(device),
                            torch.from_numpy(r_arr[sub]).to(device),
                            sm_t,
                            torch.from_numpy(pk["src_w"][sub]).to(device),
                            torch.from_numpy(pk["tg_feat"][sub]).to(device),
                            torch.from_numpy(pk["base_cond"][sub]).to(device),
                            torch.from_numpy(rstat_a[sub]).to(device),
                            torch.from_numpy(ycpx_a[sub]).to(device),
                            torch.from_numpy(ytw_a[sub]).to(device),
                            torch.from_numpy(pk["u_lm"][sub]).to(device),
                            t_gstat,
                            torch.from_numpy(pk["g_bt"][sub]).to(device),
                            t_gbm,
                        )
                    outs.append(po.float().cpu().numpy().astype(np.float64))
                return row_zscore_np(np.vstack(outs))

            bm = pk["src_mask"]
            pf = _run(np.arange(n_q), bm)
            multi = bm.sum(axis=1) >= 2.0
            if not np.any(multi):
                return pf, pf
            jks, jkc = np.zeros_like(pf), np.zeros((n_q, 1), dtype=np.float64)
            for si in range(6):
                hs = multi & (bm[:, si] > 0.5)
                if not np.any(hs):
                    continue
                is_a = np.where(hs)[0]
                ms = bm[is_a].copy()
                ms[:, si] = 0.0
                jks[is_a] += _run(is_a, ms)
                jkc[is_a] += 1.0
            jka = np.where(jkc > 0, jks / np.maximum(jkc, 1.0), pf)
            return pf, row_zscore_np(np.where(jkc > 0, 0.67 * pf + 0.33 * jka, pf))

        va_full_s, va_tta_s, te_tta_s = [], [], []
        for s_i in range(n_seeds):
            seed_c = 50500 + fold_id * 71 + s_i * 173
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = Gene500TransformerNet(
                tok_dim=101, tg_dim=tg_emb.shape[1], cond_dim=pk_tr["base_cond"].shape[-1],
                gene_feat_dim=37, n_scored=n_sc, d_ctx=256, d_gene=64,
                n_ctx_heads=8, n_gene_heads=4, n_gene_layers=2, dropout=0.16,
            ).to(device)
            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.5e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    sm = apply_line_subset_dropout(t_smask[idx], p_row=0.55, p_drop=0.35)
                    sw = t_sw[idx]
                    stok = t_stok[idx] + 0.06 * torch.randn_like(t_stok[idx]) * sm.unsqueeze(-1)
                    kc = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ycpx.dtype)
                    kt = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ytw.dtype)

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, delta = model(
                            stok, t_sraw[idx], t_sridge[idx], sm, sw,
                            t_tgf[idx], t_cond[idx], t_rstat[idx],
                            t_ycpx[idx] * kc, t_ytw[idx] * kt,
                            t_ulm[idx], t_gstat, t_gbt[idx], t_gbm,
                        )
                        loss = noise_seeking_pearson_loss(po.float(), t_yn[idx], t_ym[idx], t_w[idx], delta.float())
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                if ep >= swa_start:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_m.parameters(), model.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_m.parameters(), model.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, ycpx_va, ytw_va, rstat_va)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, ycpx_te, ytw_te, rstat_te)
            va_full_s.append(pf)
            va_tta_s.append(pt)
            te_tta_s.append(pte)

        va_stack = np.stack(va_tta_s, axis=0)
        va_ens = row_zscore_np(np.mean(va_stack, axis=0))
        va_full = row_zscore_np(np.mean(np.stack(va_full_s, axis=0), axis=0))
        var_va = np.mean(np.var(va_stack, axis=0), axis=1)
        te_fold = row_zscore_np(np.mean(np.stack(te_tta_s, axis=0), axis=0))
        te_accum += te_fold / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_f, _ = score_pearson(y_va_true, va_full, tg_va, scored_genes)
        sc_t, _ = score_pearson(y_va_true, va_ens, tg_va, scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array([int(tr_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64)
        f_ids = np.full(len(va_idx), fold_id, dtype=np.int64)
        np.savez_compressed(
            ckpt_path, val_idx=va_idx, fold_ids=f_ids, k_scored=k_sc_va,
            va_ens=va_ens.astype(np.float32), var_va=var_va.astype(np.float32), te_fold=te_fold.astype(np.float32),
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(f_ids)
        k_scored_list.append(k_sc_va)
        oof_list.append(va_ens)
        var_list.append(var_va)
        print(f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): full={sc_f:.5f} | {n_seeds}-seed Gene500XForm+TTA={sc_t:.5f}", flush=True)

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

    print(f"\n=== Step 50 Direct 500-Gene AdaLN-Zero Transformer Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} Gene500XForm nets + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step50_gpu_gene500_transformer_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_gene500_transformer.json").write_text(
        json.dumps({"step50_gene500_transformer": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-100_step50_gpu_gene500_transformer.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

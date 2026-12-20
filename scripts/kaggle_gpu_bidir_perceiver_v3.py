"""Modal / Kaggle / Colab GPU Trainer — Step 44: Bi-Directional Latent<->Gene PathwayPerceiver (Rank-8 Orthogonal Subspace).

Directly builds on our massive Step 40b breakthrough (+0.00385 Stage-1, +0.00181 GKF_0pct,
+0.00053 Public LB -> 0.68328!) with four principled architectural upgrades:
  1. **Dual-View 32 Co-Expression Module Patches**: partitions all 6,546 source genes along
     BOTH (PC1, PC2) angle (16 patches) AND (PC3, PC4) angle (16 patches), giving the
     Perceiver two orthogonal transcriptome-wide views of cellular pathway state.
  2. **Bi-Directional Latent <-> 500-Gene Message Passing (O(500 x 96) FlashAttention)**:
       - Pass 1: Latents(96) <- Inputs(41) -> 4 Self-Attn -> Genes(500) <- Latents(96)
       - Pass 2: **Latents(96) <- Genes(500)** (all 500 output genes report back to pathway
         hubs!) -> 2 Self-Attn -> **Genes(500) <- Latents(96)** (coordinated 500-gene readout!)
     Captures full gene-to-gene co-expression coordination across all 500 scored genes at
     O(500 x 96) cost instead of O(500^2)!
  3. **Rank-8 sqrt(500)-Scaled Orthogonal Subspace Residual Head**: upgrades Step 40b's 1D
     ``u_lm`` head (which alone fixed RPE1 p53-WT sign inversions!) to an orthonormal rank-8
     line-specific systemic basis ``U_l`` (PC0 = u_lm, PC1..7 = top orthogonal line stress
     axes), conditioned on source-line 8-axis systemic coordinates and zero-initialized.
  4. **5 Seeds x 115 Epochs** + BioAug same-line Mixup + Line/Retrieval Dropout + SWA +
     Jackknife TTA + ``by_gene_full`` test lookup + fp16 + per-fold checkpointing
     (``BIDIR_FOLDS`` env var).

Strictly uses ONLY the 6 official competition files, exact ``cross_line_10fold`` parity.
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


def row_zscore_torch(x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=-1, keepdim=True)
    sd = torch.sqrt((xc * xc).mean(dim=-1, keepdim=True) + 1e-8)
    return xc / sd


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


def apply_line_subset_dropout(src_mask: torch.Tensor, p_row: float = 0.55, p_drop: float = 0.35) -> torch.Tensor:
    n_obs = src_mask.sum(dim=1, keepdim=True)
    can_drop = (n_obs >= 2.0) & (torch.rand((src_mask.shape[0], 1), device=src_mask.device) < p_row)
    keep = (torch.rand_like(src_mask) >= p_drop).to(src_mask.dtype)
    nm = torch.where(can_drop, src_mask * keep, src_mask)
    empty = (nm.sum(dim=1, keepdim=True) < 0.5) & (n_obs >= 1.0)
    if torch.any(empty):
        rs = torch.rand_like(src_mask) * src_mask - (1.0 - src_mask)
        rescue = torch.zeros_like(src_mask).scatter_(1, rs.argmax(dim=1, keepdim=True), 1.0)
        nm = torch.where(empty, rescue, nm)
    return nm


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_q: int, d_kv: int, d_model: int, n_heads: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_q)
        self.norm_kv = nn.LayerNorm(d_kv)
        self.q_proj = nn.Linear(d_q, d_model)
        self.k_proj = nn.Linear(d_kv, d_model)
        self.v_proj = nn.Linear(d_kv, d_model)
        self.out_proj = nn.Linear(d_model, d_q)
        self.drop = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(d_q)
        self.ff = nn.Sequential(
            nn.Linear(d_q, 2 * d_q),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_q, d_q),
            nn.Dropout(dropout),
        )

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, nq, _ = q_in.shape
        nk = kv_in.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(b, nq, self.n_heads, self.d_head).transpose(1, 2)
        kv_h = self.norm_kv(kv_in)
        k = self.k_proj(kv_h).view(b, nk, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_h).view(b, nk, self.n_heads, self.d_head).transpose(1, 2)
        attn_mask = (kv_mask[:, None, None, :] > 0.5) if kv_mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, nq, -1)
        x = q_in + self.drop(self.out_proj(out))
        return x + self.ff(self.norm_ff(x))


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 3 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(3 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop(self.proj(out))
        return x + self.ff(self.norm2(x))


class BiDirPathwayPerceiver(nn.Module):
    """Bi-Directional Latent<->Gene Message-Passing Perceiver IO + Rank-8 Orthogonal Subspace Residual."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        cond_dim: int,
        raw_dim: int = 6546,
        n_patches_per_view: int = 16,
        n_latents: int = 96,
        n_scored: int = 500,
        k_sys: int = 8,
        gene_static_dim: int = 60,
        d_model: int = 256,
        d_gene: int = 160,
        n_heads: int = 8,
        dropout: float = 0.16,
    ) -> None:
        super().__init__()
        self.n_patches = n_patches_per_view
        self.patch_size = math.ceil(raw_dim / n_patches_per_view)
        self.pad_raw = self.patch_size * n_patches_per_view - raw_dim

        # Input tokens: 6 source + 16 view1 patches + 16 view2 patches + 1 ctx + 2 retrieval = 41 tokens
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)
        self.src_enc = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, d_model), nn.GELU())
        self.patch1_id_emb = nn.Parameter(torch.randn(1, n_patches_per_view, d_model) * 0.02)
        self.patch1_enc = nn.Sequential(nn.LayerNorm(self.patch_size), nn.Linear(self.patch_size, d_model), nn.GELU())
        self.patch2_id_emb = nn.Parameter(torch.randn(1, n_patches_per_view, d_model) * 0.02)
        self.patch2_enc = nn.Sequential(nn.LayerNorm(self.patch_size), nn.Linear(self.patch_size, d_model), nn.GELU())
        self.ctx_enc = nn.Sequential(nn.LayerNorm(tg_dim + cond_dim + 6), nn.Linear(tg_dim + cond_dim + 6, d_model), nn.GELU())
        self.cpx_tok_enc = nn.Sequential(nn.LayerNorm(n_scored + 6), nn.Linear(n_scored + 6, d_model), nn.GELU())
        self.tw_tok_enc = nn.Sequential(nn.LayerNorm(n_scored + 6), nn.Linear(n_scored + 6, d_model), nn.GELU())

        # Pass 1: 96 Biological Pathway Latents
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)
        self.xattn_in = CrossAttentionBlock(d_model, d_model, d_model, n_heads=n_heads, dropout=dropout)
        self.lat_blocks_1 = nn.ModuleList([SelfAttentionBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(4)])

        # Context-conditioned per-source Ridge & Raw gating + Retrieval skip scales
        self.ridge_gate = nn.Linear(d_model + cond_dim, 6)
        self.raw_gate = nn.Linear(d_model + cond_dim, 6)
        self.skip_scales = nn.Linear(d_model + cond_dim + 6, 4)

        # 500-Gene Biological Query Projection
        self.gene_emb = nn.Parameter(torch.randn(1, n_scored, 32) * 0.02)
        self.gene_q_proj = nn.Sequential(
            nn.LayerNorm(gene_static_dim + 32 + 17 + cond_dim),
            nn.Linear(gene_static_dim + 32 + 17 + cond_dim, d_gene),
            nn.GELU(),
        )

        # Bi-Directional Latent <-> 500-Gene Message Passing!
        # Round 1: Genes read from Latents
        self.g_from_l_1 = CrossAttentionBlock(d_gene, d_model, d_gene, n_heads=8, dropout=dropout)
        # Write-back: Latents aggregate all 500 updated Gene tokens -> 2 global coordination Self-Attn blocks!
        self.l_from_g = CrossAttentionBlock(d_model, d_gene, d_model, n_heads=n_heads, dropout=dropout)
        self.lat_blocks_2 = nn.ModuleList([SelfAttentionBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(2)])
        self.lat_norm_out = nn.LayerNorm(d_model)
        # Round 2: Genes read coordinated global state back from Latents!
        self.g_from_l_2 = CrossAttentionBlock(d_gene, d_model, d_gene, n_heads=8, dropout=dropout)

        self.gene_head = nn.Sequential(nn.LayerNorm(d_gene), nn.Linear(d_gene, 1))
        nn.init.zeros_(self.gene_head[-1].weight)
        nn.init.zeros_(self.gene_head[-1].bias)

        # Clean 1D sqrt(500)-scaled u_lm Residual Head (removes Step 44 Rank-8 RPE1 over-swing while keeping BiDir gains!)
        self.sys8_head = nn.Sequential(
            nn.Linear(d_model + cond_dim + 6 * k_sys, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.sys8_head[-1].weight)
        nn.init.zeros_(self.sys8_head[-1].bias)

        self.aux_head = nn.Sequential(nn.Linear(d_model, 384), nn.GELU(), nn.Dropout(dropout), nn.Linear(384, 256))

    def forward(
        self,
        src_tok: torch.Tensor,
        src_raw_v1: torch.Tensor,
        src_raw_v2: torch.Tensor,
        src_raw500: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        src_sys_c: torch.Tensor,
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        ret_stats: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        u_sys8: torch.Tensor,
        same_fam500: torch.Tensor,
        gene_static: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = src_tok.shape[0]
        pad_src = src_mask < 0.5

        t_src = self.src_enc(src_tok) + self.src_id_emb
        if self.pad_raw > 0:
            zpad = torch.zeros((b, self.pad_raw), device=src_raw_v1.device, dtype=src_raw_v1.dtype)
            x1 = torch.cat([src_raw_v1, zpad], dim=1)
            x2 = torch.cat([src_raw_v2, zpad], dim=1)
        else:
            x1, x2 = src_raw_v1, src_raw_v2
        t_p1 = self.patch1_enc(x1.view(b, self.n_patches, self.patch_size)) + self.patch1_id_emb
        t_p2 = self.patch2_enc(x2.view(b, self.n_patches, self.patch_size)) + self.patch2_id_emb
        t_ctx = self.ctx_enc(torch.cat([tg_feat, base_cond, ret_stats], dim=-1)).unsqueeze(1)
        t_cpx = self.cpx_tok_enc(torch.cat([y_cpx, ret_stats], dim=-1)).unsqueeze(1)
        t_tw = self.tw_tok_enc(torch.cat([y_tw, ret_stats], dim=-1)).unsqueeze(1)

        inp_tok = torch.cat([t_src, t_p1, t_p2, t_ctx, t_cpx, t_tw], dim=1)  # [B, 41, D]
        inp_mask = torch.cat([src_mask, torch.ones((b, 2 * self.n_patches + 3), device=src_mask.device, dtype=src_mask.dtype)], dim=1)

        # Pass 1: Latents <- Inputs
        lat = self.latents.expand(b, -1, -1)
        lat = self.xattn_in(lat, inp_tok, inp_mask)
        for blk in self.lat_blocks_1:
            lat = blk(lat)
        lat_p1 = lat.mean(dim=1)

        # Learned per-source Ridge & Raw gating
        gate_in = torch.cat([lat_p1, base_cond], dim=-1)
        lr = (self.ridge_gate(gate_in) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wr = torch.softmax(lr, dim=-1) * src_mask
        wr = wr / wr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_ridge = row_zscore_torch((wr.unsqueeze(-1) * src_ridge).sum(dim=1))

        lx = (self.raw_gate(gate_in) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wx = torch.softmax(lx, dim=-1) * src_mask
        wx = wx / wx.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_raw = row_zscore_torch((wx.unsqueeze(-1) * src_raw500).sum(dim=1))

        # 500-Gene Queries
        g_stat = gene_static.unsqueeze(0).expand(b, -1, -1)
        g_emb = self.gene_emb.expand(b, -1, -1)
        cond_exp = base_cond.unsqueeze(1).expand(b, g_stat.shape[1], -1)
        sr_m = (src_ridge * src_mask.unsqueeze(-1)).transpose(1, 2)
        sx_m = (src_raw500 * src_mask.unsqueeze(-1)).transpose(1, 2)
        dyn_g = torch.cat([sr_m, sx_m, torch.stack([y_ridge, y_raw, y_cpx, y_tw, same_fam500], dim=-1)], dim=-1)
        g_h = self.gene_q_proj(torch.cat([g_stat, g_emb, dyn_g, cond_exp], dim=-1))

        # Bi-Directional Latent <-> 500-Gene Message Passing!
        g_h = self.g_from_l_1(g_h, lat)       # Genes <- Latents (Round 1)
        lat = self.l_from_g(lat, g_h)         # Latents <- Genes (Write-back!)
        for blk in self.lat_blocks_2:
            lat = blk(lat)                    # Global pathway coordination across all 500 genes!
        lat = self.lat_norm_out(lat)
        g_h = self.g_from_l_2(g_h, lat)       # Genes <- Latents (Round 2 coordinated readout!)

        delta_500 = self.gene_head(g_h).squeeze(-1)
        lat_pool = lat.mean(dim=1)

        # Clean 1D sqrt(500)-scaled u_lm shift (axis 0 only — prevents Rank-8 RPE1 over-swing!)
        src_sys_flat = (src_sys_c * src_mask.unsqueeze(-1)).reshape(b, -1)
        c_ulm = 0.25 * torch.tanh(self.sys8_head(torch.cat([lat_pool, base_cond, src_sys_flat], dim=-1))) * math.sqrt(500.0)
        y_sys8 = c_ulm * u_sys8[:, 0, :]

        sc = F.softplus(self.skip_scales(torch.cat([lat_pool, base_cond, ret_stats], dim=-1)))
        y_out = (
            (0.80 + 0.30 * sc[:, 0:1]) * y_ridge
            + 0.15 * sc[:, 1:2] * y_raw
            + 0.30 * sc[:, 2:3] * y_cpx
            + 0.20 * sc[:, 3:4] * y_tw
            + delta_500
            + y_sys8
        )
        return y_out, self.aux_head(lat_pool)


def masked_pearson_mse_loss(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    y_norm: torch.Tensor,
    mask: torch.Tensor,
    row_w: torch.Tensor,
    mse_weight: float = 0.12,
) -> torch.Tensor:
    cnt = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = pred * mask
    ym = y_true * mask
    pc = (pm - pm.sum(dim=1, keepdim=True) / cnt) * mask
    yc = (ym - ym.sum(dim=1, keepdim=True) / cnt) * mask
    num = (pc * yc).sum(dim=1)
    den = torch.sqrt((pc * pc).sum(dim=1).clamp(min=1e-8) * (yc * yc).sum(dim=1).clamp(min=1e-8))
    l_pear = 1.0 - num / den
    p_z = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    l_mse = (((p_z - y_norm * mask) ** 2) * mask).sum(dim=1) / cnt.squeeze(1)
    return ((l_pear + mse_weight * l_mse) * row_w).sum() / row_w.sum().clamp(min=1e-6)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"=== Step 45: BiDir-Perceiver v3 (Bi-Dir Latent<->Gene + Clean 1D u_lm + 5 EDA Feats) | device={device} ===", flush=True)

    data_dir = find_data_dir()
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=1)
    genes_df = pd.read_csv(data_dir / "genes.csv")
    base_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")

    gene_cols = [c for c in train_df.columns if c not in META_COLS]
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    g2c = {g: i for i, g in enumerate(gene_cols)}
    scored_col_idx = np.array([g2c[g] for g in scored_genes], dtype=np.int64)
    sg2i = {g: i for i, g in enumerate(scored_genes)}
    n_sc = len(scored_genes)

    g_to_sym = dict(zip(genes_df["gene_id"].astype(str), genes_df["symbol"].astype(str)))
    out_prefs = [re.sub(r"[0-9].*$", "", g_to_sym.get(g, "").upper()) for g in scored_genes]

    meta_df = train_df[list(META_COLS)].reset_index(drop=True)
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32)
    del train_df

    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(np.maximum(base_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
        for ln in ALL_LINES
    }
    b_mat_all = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    lm_mat_all = np.vstack([np.nan_to_num(lm_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), nan=0.0) for ln in ALL_LINES]).T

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
    x_src_norm_full = np.zeros_like(x_imp_full, dtype=np.float32)
    for ln in ALL_LINES:
        rows = np.where(meta_df["line"].to_numpy() == ln)[0]
        x_src_norm_full[rows] = (x_imp_full[rows] / line_rms_full[ln]).astype(np.float32)
    y500_full_z = row_zscore_np(x_imp_full[:, scored_col_idx])

    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for idx_r, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    n_splits, n_seeds, n_epochs, swa_start, batch_size = 10, 4, 110, 78, 128
    k_sys = 8
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step45_bidir_perceiver_v3"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f_env = os.environ.get("BIDIR3_FOLDS", "").strip()
    target_folds = {int(x) for x in f_env.split(",") if x.strip()} if f_env else set(range(n_splits))

    val_idx_list, fold_id_list, k_scored_list, oof_list, var_list = [], [], [], [], []
    te_accum = np.zeros((len(test_df), n_sc), dtype=np.float64)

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
            print(f"Fold {fold_id:02d}: resumed from checkpoint {ckpt_path}", flush=True)
            continue
        if fold_id not in target_folds:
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
        x_src_norm_tr = np.zeros_like(x_imp_tr, dtype=np.float32)
        for ln, rows in line_rows_tr.items():
            if rows:
                x_src_norm_tr[rows] = (x_imp_tr[rows] / line_rms_tr[ln]).astype(np.float32)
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
        _, s_t, vt_big = randomized_svd(x_rn_c, n_components=256, random_state=42 + fold_id)
        vt_tok, vt_aux = vt_big[:96], vt_big[:256]

        # Dual-view co-expression module orderings: View 1 (PC1, PC2) + View 2 (PC3, PC4)!
        gene_order_1 = np.argsort(np.arctan2(vt_tok[1], vt_tok[0]))
        gene_order_2 = np.argsort(np.arctan2(vt_tok[3], vt_tok[2]))

        v_gene = vt_tok[:64].T * np.sqrt(np.maximum(s_t[:64], 1e-8))[None, :]
        v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)
        b_z = (b_mat_all - b_mat_all.mean(axis=0, keepdims=True)) / np.maximum(b_mat_all.std(axis=0, keepdims=True), 1e-6)
        lm_z = (lm_mat_all - lm_mat_all.mean(axis=0, keepdims=True)) / np.maximum(lm_mat_all.std(axis=0, keepdims=True), 1e-6)
        tg_emb = np.hstack([v_gene, b_z, np.ones((len(gene_cols), 1), dtype=np.float64)]).astype(np.float32)
        # Enriched 500-gene static biological identity: 48 SVD + 6 baseline + 6 line_mean = 60 dims!
        gene_static_500 = np.hstack([v_gene[scored_col_idx, :48], b_z[scored_col_idx], lm_z[scored_col_idx]]).astype(np.float32)

        x_mean_tr = np.mean(x_src_norm_tr, axis=0, keepdims=True).astype(np.float64)
        raw_std_tr = np.maximum(np.std(x_src_norm_tr - x_mean_tr, axis=0, keepdims=True), 1e-6).astype(np.float32)

        # Build Rank-8 Orthogonal Subspace bases in BOTH 500-gene scored space and 6,546-gene space
        sys_b500 = np.zeros((len(ALL_LINES), k_sys, n_sc), dtype=np.float32)
        sys_b6546 = np.zeros((len(ALL_LINES), k_sys, len(gene_cols)), dtype=np.float32)
        for li, ln in enumerate(ALL_LINES):
            rows = line_rows_tr[ln]
            u0_5 = u_lm_500[ln].astype(np.float64)
            bl5 = [u0_5]
            if len(rows) >= k_sys + 4:
                y5 = row_zscore_np(np.nan_to_num(x_tr[rows][:, scored_col_idx].astype(np.float64), nan=0.0))
                y5r = y5 - (y5 @ u0_5)[:, None] * u0_5[None, :]
                _, _, vt5 = randomized_svd(y5r, n_components=k_sys - 1, random_state=160 + fold_id + li)
                for j in range(vt5.shape[0]):
                    v = vt5[j].astype(np.float64)
                    v -= float(v.mean())
                    for b_v in bl5:
                        v -= float(np.dot(v, b_v)) * b_v
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        bl5.append(v / nrm)
            for j, b_v in enumerate(bl5[:k_sys]):
                sys_b500[li, j] = b_v.astype(np.float32)

            u0_6 = u_lm_6546[ln].astype(np.float64)
            bl6 = [u0_6]
            if len(rows) >= k_sys + 4:
                y6 = row_zscore_np(x_src_norm_tr[rows].astype(np.float64))
                y6r = y6 - (y6 @ u0_6)[:, None] * u0_6[None, :]
                _, _, vt6 = randomized_svd(y6r, n_components=k_sys - 1, random_state=180 + fold_id + li)
                for j in range(vt6.shape[0]):
                    v = vt6[j].astype(np.float64)
                    v -= float(v.mean())
                    for b_v in bl6:
                        v -= float(np.dot(v, b_v)) * b_v
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        bl6.append(v / nrm)
            for j, b_v in enumerate(bl6[:k_sys]):
                sys_b6546[li, j] = b_v.astype(np.float32)

        def _whiten(x_mat: np.ndarray, mdf: pd.DataFrame) -> np.ndarray:
            out = np.zeros_like(x_mat, dtype=np.float32)
            for li, ln in enumerate(ALL_LINES):
                rows = np.where(mdf["line"].to_numpy() == ln)[0]
                if len(rows) == 0:
                    continue
                sub = row_zscore_np(x_mat[rows].astype(np.float64))
                u6 = sys_b6546[li].astype(np.float64)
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

        def build_pack_b(mdf, bg, x_imp_m, lrms):
            n_r = len(mdf)
            src_tok = np.zeros((n_r, 6, 101 + k_sys), dtype=np.float32)
            src_raw500 = np.zeros((n_r, 6, n_sc), dtype=np.float32)
            src_sys_c = np.zeros((n_r, 6, k_sys), dtype=np.float32)
            src_idx = np.zeros((n_r, 6), dtype=np.int64)
            src_mask = np.zeros((n_r, 6), dtype=np.float32)
            src_w = np.zeros((n_r, 6), dtype=np.float32)
            tg_f = np.zeros((n_r, tg_emb.shape[1]), dtype=np.float32)
            line_oh = np.zeros((n_r, 6), dtype=np.float32)
            base_f = np.zeros((n_r, 5), dtype=np.float32)
            eda_f = np.zeros((n_r, 5), dtype=np.float32)
            tgt_li = np.zeros(n_r, dtype=np.int64)
            same_f = np.zeros((n_r, n_sc), dtype=np.float32)
            xm_flat = x_mean_tr.ravel()

            for i, (tl, g, sym) in enumerate(zip(mdf["line"], mdf["target_gene"], mdf["target_symbol"])):
                t_ln, sg_i = str(tl), str(g)
                tgt_li[i] = a2i[t_ln]
                line_oh[i, a2i[t_ln]] = 1.0
                pr = re.sub(r"[0-9].*$", "", str(sym).upper())
                if len(pr) >= 3:
                    for j, op in enumerate(out_prefs):
                        if op == pr:
                            same_f[i, j] = 1.0
                col = g2c.get(sg_i)
                eda_f[i, 4] = 1.0 if col is not None else 0.0
                b_t = float(baseline_log[t_ln][col]) if col is not None else 0.0
                b_m = float(np.mean(b_mat_all[col])) if col is not None else 0.0
                if col is not None:
                    tg_f[i] = tg_emb[col]
                else:
                    tg_f[i, -1] = 0.0
                b_srcs = []
                src_v5_list = []
                for s_ln, (sr, nc) in bg.get(sg_i, {}).items():
                    if s_ln == t_ln:
                        continue
                    si = a2i[s_ln]
                    w = float(nc) / (float(nc) + 30.0)
                    vn = x_imp_m[sr] / lrms[s_ln]
                    v5 = vn[scored_col_idx]
                    src_v5_list.append(v5)
                    v5c = v5 - float(v5.mean())
                    v5z = (v5c / max(float(np.std(v5c)), 1e-8)).astype(np.float32)
                    src_raw500[i, si] = v5z
                    sc_c = (sys_b500[si] @ v5z).astype(np.float32) / math.sqrt(float(n_sc))
                    src_sys_c[i, si] = sc_c
                    bs = float(baseline_log[s_ln][col]) if col is not None else 0.0
                    b_srcs.append(bs)
                    src_tok[i, si, :96] = ((vn - xm_flat) @ vt_tok.T).astype(np.float32)
                    src_tok[i, si, 96:101] = (math.log1p(float(nc)) / 7.0, math.log1p(float(np.sqrt(np.mean(vn * vn)))), float(np.dot(vn, u_lm_6546[s_ln])), w, bs / 5.0)
                    src_tok[i, si, 101:] = sc_c
                    src_idx[i, si] = sr
                    src_mask[i, si] = 1.0
                    src_w[i, si] = w
                if src_v5_list:
                    sm_arr = np.stack(src_v5_list, axis=0)
                    eda_f[i, 2] = float(np.mean(sm_arr))
                    eda_f[i, 3] = float(np.mean(sm_arr > 0.0))
                    if len(src_v5_list) >= 2:
                        mc = sm_arr - sm_arr.mean(axis=1, keepdims=True)
                        mu = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
                        cm = mu @ mu.T
                        vals = cm[np.triu_indices(len(src_v5_list), k=1)]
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
                "src_tok": src_tok, "src_raw500": src_raw500, "src_sys_c": src_sys_c, "src_idx": src_idx,
                "src_mask": src_mask, "src_w": src_w, "tg_feat": tg_f,
                "base_cond": cond, "tgt_li": tgt_li, "same_fam": same_f,
            }

        pk_tr = build_pack_b(meta_use, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_va = build_pack_b(meta_va, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_te = build_pack_b(test_df, by_gene_full, x_imp_full, line_rms_full)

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
        x_use_norm = np.vstack([x_src_norm_tr[r] for r in use_pos])
        y_aux_tr = ((x_use_norm - x_mean_tr) @ vt_aux.T).astype(np.float32)
        y_aux_tr = (y_aux_tr - y_aux_tr.mean(axis=0, keepdims=True)) / np.maximum(y_aux_tr.std(axis=0, keepdims=True), 1e-6)
        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)
        n_use = len(meta_use)

        # Dual-view pre-standardized module-ordered 6,546 banks on GPU
        x_std_tr = ((x_src_norm_tr - x_mean_tr.astype(np.float32)) / raw_std_tr).astype(np.float32)
        x_std_full = ((x_src_norm_full - x_mean_tr.astype(np.float32)) / raw_std_tr).astype(np.float32)
        t_v1_tr = torch.from_numpy(x_std_tr[:, gene_order_1]).to(device)
        t_v2_tr = torch.from_numpy(x_std_tr[:, gene_order_2]).to(device)
        t_v1_full = torch.from_numpy(x_std_full[:, gene_order_1]).to(device)
        t_v2_full = torch.from_numpy(x_std_full[:, gene_order_2]).to(device)

        t_gstat = torch.from_numpy(gene_static_500).to(device)
        t_sys500 = torch.from_numpy(sys_b500).to(device)
        t_stok = torch.from_numpy(pk_tr["src_tok"]).to(device)
        t_sraw5 = torch.from_numpy(pk_tr["src_raw500"]).to(device)
        t_ssys = torch.from_numpy(pk_tr["src_sys_c"]).to(device)
        t_sidx = torch.from_numpy(pk_tr["src_idx"]).to(device)
        t_smask = torch.from_numpy(pk_tr["src_mask"]).to(device)
        t_sw = torch.from_numpy(pk_tr["src_w"]).to(device)
        t_sridge = torch.from_numpy(ridge_tr).to(device)
        t_ycpx = torch.from_numpy(ycpx_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_rstat = torch.from_numpy(rstat_tr).to(device)
        t_tgf = torch.from_numpy(pk_tr["tg_feat"]).to(device)
        t_cond = torch.from_numpy(pk_tr["base_cond"]).to(device)
        t_tli = torch.from_numpy(pk_tr["tgt_li"]).to(device)
        t_sfam = torch.from_numpy(pk_tr["same_fam"]).to(device)
        t_yz = torch.from_numpy(y_tr_zero).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_yaux = torch.from_numpy(y_aux_tr).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w = torch.from_numpy(w_tr).to(device)

        line_id_tr = pk_tr["tgt_li"]
        same_line_pools = [torch.from_numpy(np.where(line_id_tr == li)[0]).to(device) for li in range(6)]

        def _pool_bank(sidx_t, sw_t, sm_t, bank):
            we = sw_t * sm_t
            wn = we / we.sum(dim=1, keepdim=True).clamp(min=1e-6)
            return (wn.unsqueeze(-1) * bank[sidx_t]).sum(dim=1)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, ycpx_a, ytw_a, rstat_a, b_v1, b_v2):
            net.eval()
            n_q = len(r_arr)

            def _run(idx_a, m_over):
                outs = []
                for st in range(0, len(idx_a), 256):
                    sub = idx_a[st : st + 256]
                    sm_t = torch.from_numpy(m_over[st : st + 256]).to(device)
                    sw_t = torch.from_numpy(pk["src_w"][sub]).to(device)
                    sidx_t = torch.from_numpy(pk["src_idx"][sub]).to(device)
                    tli_t = torch.from_numpy(pk["tgt_li"][sub]).to(device)
                    rv1 = _pool_bank(sidx_t, sw_t, sm_t, b_v1)
                    rv2 = _pool_bank(sidx_t, sw_t, sm_t, b_v2)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, _ = net(
                            torch.from_numpy(pk["src_tok"][sub]).to(device),
                            rv1, rv2,
                            torch.from_numpy(pk["src_raw500"][sub]).to(device),
                            sm_t, sw_t,
                            torch.from_numpy(r_arr[sub]).to(device),
                            torch.from_numpy(pk["src_sys_c"][sub]).to(device),
                            torch.from_numpy(ycpx_a[sub]).to(device),
                            torch.from_numpy(ytw_a[sub]).to(device),
                            torch.from_numpy(rstat_a[sub]).to(device),
                            torch.from_numpy(pk["tg_feat"][sub]).to(device),
                            torch.from_numpy(pk["base_cond"][sub]).to(device),
                            t_sys500[tli_t],
                            torch.from_numpy(pk["same_fam"][sub]).to(device),
                            t_gstat,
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
            seed_c = 7500 + fold_id * 61 + s_i * 157
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = BiDirPathwayPerceiver(
                tok_dim=101 + k_sys, tg_dim=tg_emb.shape[1], cond_dim=pk_tr["base_cond"].shape[-1],
                raw_dim=len(gene_cols), n_patches_per_view=16, n_latents=96, n_scored=n_sc,
                k_sys=k_sys, gene_static_dim=gene_static_500.shape[1], d_model=256, d_gene=160,
                n_heads=8, dropout=0.16,
            ).to(device)
            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.15e-3, weight_decay=0.06)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.5e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    sm = apply_line_subset_dropout(t_smask[idx], p_row=0.55, p_drop=0.35)
                    sw = t_sw[idx]
                    rv1 = _pool_bank(t_sidx[idx], sw, sm, t_v1_tr)
                    rv2 = _pool_bank(t_sidx[idx], sw, sm, t_v2_tr)
                    stok, sraw5, ssys, sridge = t_stok[idx], t_sraw5[idx], t_ssys[idx], t_sridge[idx]
                    ycpx, ytw, rstat = t_ycpx[idx], t_ytw[idx], t_rstat[idx]
                    tgf, cond, tli, sfam = t_tgf[idx], t_cond[idx], t_tli[idx], t_sfam[idx]
                    yz, yn, yaux, ym, wb = t_yz[idx], t_yn[idx], t_yaux[idx], t_ym[idx], t_w[idx]

                    kc = (torch.rand((len(idx), 1), device=device) >= 0.25).to(ycpx.dtype)
                    kt = (torch.rand((len(idx), 1), device=device) >= 0.25).to(ytw.dtype)
                    ycpx, ytw = ycpx * kc, ytw * kt

                    if torch.rand(1, device=device).item() < 0.25:
                        lam = float(np.random.beta(0.4, 0.4))
                        lam = max(lam, 1.0 - lam)
                        idx2 = idx.clone()
                        for li in range(6):
                            m_li = tli == li
                            if torch.any(m_li) and len(same_line_pools[li]) > 1:
                                pool = same_line_pools[li]
                                idx2[m_li] = pool[torch.randint(0, len(pool), (int(m_li.sum().item()),), device=device)]
                        sm2, sw2 = t_smask[idx2], t_sw[idx2]
                        rv1 = lam * rv1 + (1.0 - lam) * _pool_bank(t_sidx[idx2], sw2, sm2, t_v1_tr)
                        rv2 = lam * rv2 + (1.0 - lam) * _pool_bank(t_sidx[idx2], sw2, sm2, t_v2_tr)
                        stok = lam * stok + (1.0 - lam) * t_stok[idx2]
                        sraw5 = lam * sraw5 + (1.0 - lam) * t_sraw5[idx2]
                        ssys = lam * ssys + (1.0 - lam) * t_ssys[idx2]
                        sridge = lam * sridge + (1.0 - lam) * t_sridge[idx2]
                        sm = torch.clamp(sm + sm2, max=1.0)
                        sw = lam * sw + (1.0 - lam) * sw2
                        ycpx = lam * ycpx + (1.0 - lam) * (t_ycpx[idx2] * kc)
                        ytw = lam * ytw + (1.0 - lam) * (t_ytw[idx2] * kt)
                        rstat = lam * rstat + (1.0 - lam) * t_rstat[idx2]
                        tgf = lam * tgf + (1.0 - lam) * t_tgf[idx2]
                        cond = lam * cond + (1.0 - lam) * t_cond[idx2]
                        sfam = torch.maximum(sfam, t_sfam[idx2])
                        yz = lam * yz + (1.0 - lam) * t_yz[idx2]
                        yn = row_zscore_torch(lam * yn + (1.0 - lam) * t_yn[idx2])
                        yaux = lam * yaux + (1.0 - lam) * t_yaux[idx2]
                        ym = ym * t_ym[idx2]
                        wb = lam * wb + (1.0 - lam) * t_w[idx2]

                    rv1 = rv1 + 0.06 * torch.randn_like(rv1)
                    rv2 = rv2 + 0.06 * torch.randn_like(rv2)
                    stok = stok + 0.05 * torch.randn_like(stok) * sm.unsqueeze(-1)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, pa = model(
                            stok, rv1, rv2, sraw5, sm, sw, sridge, ssys, ycpx, ytw, rstat,
                            tgf, cond, t_sys500[tli], sfam, t_gstat,
                        )
                        loss = masked_pearson_mse_loss(po.float(), yz, yn, ym, wb, mse_weight=0.12) + 0.15 * torch.mean((pa.float() - yaux) ** 2)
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

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, ycpx_va, ytw_va, rstat_va, t_v1_tr, t_v2_tr)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, ycpx_te, ytw_te, rstat_te, t_v1_full, t_v2_full)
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
        print(f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): full={sc_f:.5f} | {n_seeds}-seed BiDirPerceiverV3+TTA={sc_t:.5f}", flush=True)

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

    print(f"\n=== Step 45 BiDir-Perceiver v3 Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} BiDirPerceiverV3 nets + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step45_gpu_bidir_perceiver_v3_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_bidir_perceiver_v3.json").write_text(
        json.dumps({"step45_bidir_perceiver_v3": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-086_step45_gpu_bidir_perceiver_v3.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

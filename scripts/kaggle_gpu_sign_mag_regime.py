"""Kaggle GPU Trainer — Step 47: SignMagRegimeNet (Decoupled Polarity/Near-Zero x Robust Magnitude + 2-Hop Perturbation Graph).

Built directly from Cédric's EDA (§2 kurtosis 14.1-21.9, §3 neg/near-zero/pos regime split & row skew -1.64,
§7 target-gene signature clusters up to r=0.968) and Helium Subagent #2's Proposal 2:
  1. **Decoupled Three-Head Output Factorization** (strictly orthogonal to all signed-regression models Steps 2-46):
     - 3-way Polarity/Near-Zero Classifier (`p_neg, p_zero, p_pos`, `d_hat = p_pos - p_neg`) supervised with
       Masked Focal Cross-Entropy on row-standardized classes (`y_norm < -0.15`, `|y_norm| <= 0.15`, `y_norm > +0.15`).
     - Non-Negative Tail-Robust Magnitude Regressor (`m_hat = softplus(...)`) supervised with Masked Huber (`delta=0.8`).
     - Calibrated Residual Fusion: `g_ridge * y_ridge + g_cpx * y_cpx + g_tw * y_tw + g_fac * (d_hat * m_hat) + delta_res + c_ulm * u_lm * sqrt(500)`.
  2. **2-Hop Same-Line Perturbation-Graph Attention (K=16)**:
     - Retrieves top-16 subspace-whitened same-target-line training neighbors (strictly leak-free, excluding self)
       and runs 2-layer Cross-Attention over `(neighbor 500-gene profile, similarity, n_cells weight, complex match)`
       conditioned on Cédric's 5 EDA source-agreement & polarity features!
  3. **Pure float32 + SWA + Jackknife TTA + `by_gene_full` Test Lookup**.

Strictly uses ONLY the 6 official competition files, exact `cross_line_10fold` parity.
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


def row_zscore_np(mat: np.ndarray) -> np.ndarray:
    c = mat - np.mean(mat, axis=1, keepdims=True)
    return c / np.maximum(np.std(c, axis=1, keepdims=True), 1e-8)


def row_zscore_torch(x: torch.Tensor) -> torch.Tensor:
    c = x - x.mean(dim=1, keepdim=True)
    return c / torch.sqrt((c * c).mean(dim=1, keepdim=True) + 1e-8)


def soft_row_norm(mat: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    valid = ~np.isnan(mat)
    cnt = np.maximum(np.sum(valid, axis=1, keepdims=True), 1)
    means = np.nansum(mat, axis=1, keepdims=True) / cnt
    c = np.where(valid, mat - means, 0.0)
    stds = np.sqrt(np.sum(c * c, axis=1, keepdims=True) / cnt)
    med = float(np.median(stds[stds > 1e-8])) if np.any(stds > 1e-8) else 1.0
    return c / (np.maximum(stds, 1e-6) + alpha * med)


def score_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    g2p = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(y_true), dtype=np.float64)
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


def build_neighbors_and_retrieval(
    meta_q: pd.DataFrame,
    by_gene_src: dict[str, dict[str, tuple[int, float]]],
    x_orth_src: np.ndarray,
    meta_bank: pd.DataFrame,
    y500_bank_z: np.ndarray,
    x_orth_bank: np.ndarray,
    by_gene_bank: dict[str, dict[str, tuple[int, float]]],
    k_nbr: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (y_cpx, y_tw, ret_stats, nbr_y500 [N,K,500], nbr_meta [N,K,4], nbr_mask [N,K])."""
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
    nbr_y = np.zeros((n_q, k_nbr, n_sc), dtype=np.float32)
    nbr_meta = np.zeros((n_q, k_nbr, 4), dtype=np.float32)  # [sim, w_b, sib_level, pos_frac]
    nbr_mask = np.zeros((n_q, k_nbr), dtype=np.float32)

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

        # Combined priority score to select top-K=16 neighbors (twins + complex siblings)
        prio = osims + 0.25 * (sib_w / 6.0)
        prio[~not_self] = -5.0
        k_eff = min(k_nbr, int(not_self.sum()))
        if k_eff > 0:
            ti = np.argpartition(-prio, k_eff - 1)[:k_eff]
            ti = ti[np.argsort(-prio[ti])]
            for slot, bi in enumerate(ti):
                vy = y500_bank_z[b_rows[bi]]
                nbr_y[i, slot] = vy
                nbr_meta[i, slot] = (
                    float(osims[bi]),
                    float(b_w[bi]),
                    float(sib_w[bi] / 6.0),
                    float(np.mean(vy > 0.0)),
                )
                nbr_mask[i, slot] = 1.0

        if q_u is not None:
            k_tw = min(12, len(osims))
            ti2 = np.argpartition(-osims, k_tw - 1)[:k_tw]
            ti2 = ti2[np.argsort(-osims[ti2])]
            ts = osims[ti2]
            val = ts > 0.04
            if np.any(val):
                vi, vs = ti2[val], ts[val]
                wt = np.exp(10.0 * (vs - float(vs[0]))) * b_w[vi] * np.maximum(vs, 0.0)
                wt /= max(float(wt.sum()), 1e-12)
                vt = wt @ y500_bank_z[b_rows[vi]]
                vtc = vt - float(vt.mean())
                y_tw[i] = (vtc / max(float(np.std(vtc)), 1e-8)).astype(np.float32)
                ret_stats[i, 3] = float(vs[0])
                ret_stats[i, 4] = float(np.mean(vs[: min(5, len(vs))]))
                ret_stats[i, 5] = (1.0 / max(float(np.sum(wt * wt)), 1e-6)) / float(k_tw)

    return y_cpx, y_tw, ret_stats, nbr_y, nbr_meta, nbr_mask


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


class SignMagRegimeNet(nn.Module):
    """2-Hop Perturbation-Graph Attention + Decoupled Polarity/Near-Zero x Magnitude Factorization."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        cond_dim: int,
        n_scored: int = 500,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_scored = n_scored
        self.src_proj = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.src_line_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)
        self.q_proj = nn.Sequential(nn.Linear(tg_dim + cond_dim + 6, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.src_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ),
            num_layers=2,
        )

        # 2-Hop Perturbation-Graph Neighbor Encoder (K=16 same-line neighbors)
        self.nbr_proj = nn.Sequential(
            nn.Linear(n_scored + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.nbr_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ),
            num_layers=2,
        )
        self.nbr_attn_w = nn.Linear(d_model * 2 + 4, 1)

        self.ctx_fuse = nn.Sequential(
            nn.Linear(d_model * 3 + cond_dim + 6, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )

        # Head 1: 3-Way Polarity / Near-Zero Regime Logits [B, 500, 3]
        self.sign_head = nn.Sequential(
            nn.Linear(384 + n_scored, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_scored * 3),
        )
        # Head 2: Non-Negative Tail-Robust Magnitude Head [B, 500]
        self.mag_head = nn.Sequential(
            nn.Linear(384 + n_scored, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_scored),
        )
        # Head 3: Additive Signed Residual + Aux SVD
        self.res_head = nn.Sequential(
            nn.Linear(384, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_scored),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        self.aux_head = nn.Linear(384, 256)

        self.ridge_gate = nn.Linear(384, 6)
        self.skip_scales = nn.Linear(384 + 6, 5)  # [ridge, cpx, tw, nbr_pool, sign_mag]
        self.ulm_head = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.ulm_head[-1].weight)
        nn.init.zeros_(self.ulm_head[-1].bias)

    def forward(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        ret_stats: torch.Tensor,
        nbr_y: torch.Tensor,        # [B, K, 500]
        nbr_meta: torch.Tensor,     # [B, K, 4]
        nbr_mask: torch.Tensor,     # [B, K]
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        u_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = src_tok.size(0)
        pad_src = src_mask < 0.5

        h_src = self.src_proj(src_tok) + self.src_line_emb
        h_q = self.q_proj(torch.cat([tg_feat, base_cond, ret_stats], dim=-1)).unsqueeze(1)
        seq = torch.cat([h_src, h_q], dim=1)
        kpm = torch.cat([pad_src, torch.zeros((bsz, 1), dtype=torch.bool, device=src_tok.device)], dim=1)
        seq = self.src_enc(seq, src_key_padding_mask=kpm)
        we = src_w * src_mask
        wn = we / we.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_pool = (wn.unsqueeze(-1) * seq[:, :6, :]).sum(dim=1)
        h_q_out = seq[:, 6, :]

        # 2-Hop Perturbation-Graph Neighbor Attention
        h_nbr_in = self.nbr_proj(torch.cat([nbr_y, nbr_meta], dim=-1))
        seq_n = torch.cat([h_q_out.unsqueeze(1), h_nbr_in], dim=1)  # [B, 1+K, D]
        kpm_n = torch.cat([torch.zeros((bsz, 1), dtype=torch.bool, device=src_tok.device), nbr_mask < 0.5], dim=1)
        seq_n = self.nbr_enc(seq_n, src_key_padding_mask=kpm_n)
        h_n_q = seq_n[:, 0, :]
        h_n_k = seq_n[:, 1:, :]
        q_exp = h_n_q.unsqueeze(1).expand_as(h_n_k)
        logits_n = self.nbr_attn_w(torch.cat([q_exp, h_n_k, nbr_meta], dim=-1)).squeeze(-1)
        logits_n = logits_n.masked_fill(nbr_mask < 0.5, -1e4)
        w_nbr = torch.softmax(logits_n, dim=1) * nbr_mask
        w_nbr = w_nbr / w_nbr.sum(dim=1, keepdim=True).clamp(min=1e-6)
        y_nbr_pool = row_zscore_torch((w_nbr.unsqueeze(-1) * nbr_y).sum(dim=1))

        ctx = self.ctx_fuse(torch.cat([h_q_out, h_pool, h_n_q, base_cond, ret_stats], dim=-1))

        # Per-source Ridge anchor
        lr = (self.ridge_gate(ctx) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wr = torch.softmax(lr, dim=-1) * src_mask
        wr = wr / wr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_ridge = row_zscore_torch((wr.unsqueeze(-1) * src_ridge).sum(dim=1))

        # Decoupled Polarity/Near-Zero x Robust Magnitude Heads!
        sign_logits = self.sign_head(torch.cat([ctx, y_ridge], dim=-1)).view(bsz, self.n_scored, 3)
        sign_probs = torch.softmax(sign_logits, dim=-1)
        d_hat = sign_probs[:, :, 2] - sign_probs[:, :, 0]  # E[sign] in [-1, 1], shrinks to 0 in near-zero regime!
        m_hat = F.softplus(self.mag_head(torch.cat([ctx, torch.abs(y_ridge)], dim=-1)))
        y_fac = d_hat * m_hat

        sc = F.softplus(self.skip_scales(torch.cat([ctx, ret_stats], dim=-1)))
        g_ulm = 0.25 * torch.tanh(self.ulm_head(ctx)) * math.sqrt(500.0)
        y_out = (
            (0.75 + 0.30 * sc[:, 0:1]) * y_ridge
            + 0.25 * sc[:, 1:2] * y_cpx
            + 0.18 * sc[:, 2:3] * y_tw
            + 0.22 * sc[:, 3:4] * y_nbr_pool
            + (0.50 + 0.35 * sc[:, 4:5]) * y_fac
            + self.res_head(ctx)
            + g_ulm * u_lm
        )
        return y_out, sign_logits, m_hat, self.aux_head(ctx)


def sign_mag_regime_loss(
    y_out: torch.Tensor,
    sign_logits: torch.Tensor,
    m_hat: torch.Tensor,
    aux_pred: torch.Tensor,
    y_norm: torch.Tensor,
    y_mask: torch.Tensor,
    y_aux: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (y_out * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (y_out - pm) * y_mask
    p_z = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r = (p_z * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    l_pear = 1.0 - r

    # Tail-robust Huber on non-negative magnitude |y_norm|
    l_mag = (F.huber_loss(m_hat, torch.abs(y_norm), reduction="none", delta=0.8) * y_mask).sum(dim=1) / cnt.squeeze(1)

    # 3-way Masked Focal CE on polarity/near-zero classes (0: neg<-0.15, 1: |y|<=0.15, 2: pos>+0.15)
    cls = torch.ones_like(y_norm, dtype=torch.long)
    cls = torch.where(y_norm < -0.15, torch.zeros_like(cls), cls)
    cls = torch.where(y_norm > 0.15, torch.full_like(cls, 2), cls)
    log_p = F.log_softmax(sign_logits, dim=-1)
    pt = torch.exp(log_p.gather(-1, cls.unsqueeze(-1)).squeeze(-1))
    ce = -log_p.gather(-1, cls.unsqueeze(-1)).squeeze(-1)
    focal = ((1.0 - pt) ** 1.5) * ce
    l_sign = (focal * y_mask).sum(dim=1) / cnt.squeeze(1)

    l_aux = ((aux_pred - y_aux) ** 2).mean(dim=1)
    row_loss = 0.55 * l_pear + 0.25 * l_mag + 0.15 * l_sign + 0.10 * l_aux
    return (row_loss * weights).sum() / weights.sum().clamp(min=1e-6)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 47: SignMagRegimeNet (Decoupled Polarity/Near-Zero x Magnitude + 2-Hop Graph) | device={device} ===", flush=True)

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
    n_genes = len(gene_cols)

    meta_df = train_df[list(META_COLS)].copy().reset_index(drop=True)
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32)
    del train_df

    baseline_log = {
        ln: np.nan_to_num(np.log1p(np.maximum(base_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
        for ln in ALL_LINES
    }
    b_mat_all = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T
    b_z_all = (b_mat_all - b_mat_all.mean(axis=0, keepdims=True)) / np.maximum(b_mat_all.std(axis=0, keepdims=True), 1e-6)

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
    y500_full_z = row_zscore_np(x_imp_full[:, scored_col_idx])

    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for idx_r, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    n_splits, n_seeds, n_epochs, swa_start, batch_size = 10, 4, 105, 74, 128
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step47_sign_mag_regime"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f_env = os.environ.get("SMR_FOLDS", "").strip()
    target_folds = {int(x) for x in f_env.split(",") if x.strip()} if f_env else set(range(n_splits))

    val_idx_list, fold_id_list, k_scored_list, oof_list, var_list = [], [], [], [], []
    te_accum = np.zeros((len(test_df), n_sc), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        if fold_id not in target_folds:
            continue

        ckpt_path = ckpt_dir / f"fold_{fold_id:02d}.npz"
        if ckpt_path.exists():
            ck = np.load(ckpt_path)
            val_idx_list.append(ck["val_idx"])
            fold_id_list.append(ck["fold_ids"])
            k_scored_list.append(ck["k_scored"])
            oof_list.append(ck["va_ens"].astype(np.float64))
            var_list.append(ck["var_va"].astype(np.float64))
            te_accum += ck["te_fold"].astype(np.float64) / n_splits
            print(f"Fold {fold_id:02d}: loaded cached checkpoint", flush=True)
            continue

        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        by_gene_tr: dict[str, dict[str, tuple[int, float]]] = {}
        line_rows: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
        for r_i, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene_tr.setdefault(str(g), {})[str(ln)] = (r_i, float(nc))
            line_rows[str(ln)].append(r_i)

        x_imp_tr = x_tr.astype(np.float64).copy()
        line_rms_tr: dict[str, float] = {}
        for ln, rows in line_rows.items():
            if not rows:
                continue
            sub = x_imp_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            cm = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                sub[nan_m] = np.take(cm, np.where(nan_m)[1])
                x_imp_tr[rows] = sub
            line_rms_tr[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)
        y500_tr_z = row_zscore_np(x_imp_tr[:, scored_col_idx])

        x_rn = np.zeros_like(x_imp_tr, dtype=np.float64)
        for ln, rows in line_rows.items():
            if rows:
                x_rn[rows] = soft_row_norm(x_imp_tr[rows], 0.5)
        x_rn_c = x_rn - x_rn.mean(axis=0, keepdims=True)
        _, s_g, vt_tok = randomized_svd(x_rn_c, n_components=96, random_state=42)
        v_gene64 = vt_tok[:64].T * np.sqrt(np.maximum(s_g[:64], 1e-8))[None, :]
        v_gene64 = v_gene64 / np.maximum(np.std(v_gene64, axis=0, keepdims=True), 1e-6)
        tg_emb = np.hstack([v_gene64, b_z_all, np.ones((n_genes, 1), dtype=np.float64)]).astype(np.float32)

        x_orth_tr = np.zeros_like(x_imp_tr, dtype=np.float32)
        for ln, rows in line_rows.items():
            if not rows:
                continue
            mat = x_imp_tr[rows] / line_rms_tr[ln]
            mc = mat - mat.mean(axis=1, keepdims=True)
            u = u_lm_6546[ln]
            mo = mc - (mc @ u)[:, None] * u[None, :]
            x_orth_tr[rows] = (mo / np.maximum(np.linalg.norm(mo, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        x_orth_full = np.zeros_like(x_imp_full, dtype=np.float32)
        for ln in ALL_LINES:
            rows = np.where(meta_df["line"].to_numpy() == ln)[0]
            mat = x_imp_full[rows] / line_rms_full[ln]
            mc = mat - mat.mean(axis=1, keepdims=True)
            u = u_lm_6546[ln]
            mo = mc - (mc @ u)[:, None] * u[None, :]
            x_orth_full[rows] = (mo / np.maximum(np.linalg.norm(mo, axis=1, keepdims=True), 1e-8)).astype(np.float32)

        has_tr = np.array([
            any(s_ln != str(tl) for s_ln in by_gene_tr.get(str(g), {}))
            for tl, g in zip(meta_tr["line"], meta_tr["target_gene"])
        ], dtype=bool)
        use_pos = np.where(has_tr)[0]
        meta_use = meta_tr.iloc[use_pos].reset_index(drop=True)

        ridge_tr, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )
        ycpx_tr, ytw_tr, rstat_tr, nbry_tr, nbrm_tr, nbrk_tr = build_neighbors_and_retrieval(
            meta_use, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr, k_nbr=16
        )
        ycpx_va, ytw_va, rstat_va, nbry_va, nbrm_va, nbrk_va = build_neighbors_and_retrieval(
            meta_va, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr, k_nbr=16
        )
        ycpx_te, ytw_te, rstat_te, nbry_te, nbrm_te, nbrk_te = build_neighbors_and_retrieval(
            test_df, by_gene_full, x_orth_full, meta_df, y500_full_z, x_orth_full, by_gene_full, k_nbr=16
        )

        x_mean_tr = np.zeros(n_genes, dtype=np.float64)
        for ln, rows in line_rows.items():
            if rows:
                x_mean_tr += (x_imp_tr[rows] / line_rms_tr[ln]).sum(axis=0)
        x_mean_tr /= float(len(meta_tr))

        def build_pack_sm(mdf, bg, x_imp_m, lrms):
            n_r = len(mdf)
            src_tok = np.zeros((n_r, 6, 101), dtype=np.float32)
            src_mask = np.zeros((n_r, 6), dtype=np.float32)
            src_w = np.zeros((n_r, 6), dtype=np.float32)
            tg_f = np.zeros((n_r, tg_emb.shape[1]), dtype=np.float32)
            line_oh = np.zeros((n_r, 6), dtype=np.float32)
            base_f = np.zeros((n_r, 5), dtype=np.float32)
            eda_f = np.zeros((n_r, 5), dtype=np.float32)
            u_lm = np.zeros((n_r, n_sc), dtype=np.float32)

            for i, (tl, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
                t_ln, sg_i = str(tl), str(g)
                line_oh[i, a2i[t_ln]] = 1.0
                u_lm[i] = u_lm_500[t_ln].astype(np.float32)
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
                    w = (float(nc) / (float(nc) + 30.0)) * (0.65 if s_ln in EXTRA_LINES else 1.0)
                    vn = x_imp_m[sr] / lrms[s_ln]
                    v5_list.append(vn[scored_col_idx])
                    bs = float(baseline_log[s_ln][col]) if col is not None else 0.0
                    b_srcs.append(bs)
                    src_tok[i, si, :96] = ((vn - x_mean_tr) @ vt_tok.T).astype(np.float32)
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
                "src_tok": src_tok, "src_mask": src_mask, "src_w": src_w,
                "tg_feat": tg_f, "base_cond": cond, "u_lm": u_lm,
            }

        pk_tr = build_pack_sm(meta_use, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_va = build_pack_sm(meta_va, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_te = build_pack_sm(test_df, by_gene_full, x_imp_full, line_rms_full)
        tk_std = np.maximum(pk_tr["src_tok"][:, :, :96].std(axis=(0, 1), keepdims=True), 1e-6)
        for pk in (pk_tr, pk_va, pk_te):
            pk["src_tok"][:, :, :96] = pk["src_tok"][:, :, :96] / tk_std

        y_raw = x_tr[use_pos][:, scored_col_idx].astype(np.float64)
        y_mask_tr = ~np.isnan(y_raw)
        for ii, gg in enumerate(meta_use["target_gene"]):
            si = sg2i.get(str(gg))
            if si is not None:
                y_mask_tr[ii, si] = False
        y_tr_norm = np.zeros((len(use_pos), n_sc), dtype=np.float32)
        for ii in range(len(use_pos)):
            m = y_mask_tr[ii]
            if m.sum() >= 2:
                v = y_raw[ii, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    y_tr_norm[ii, m] = (vc / sd).astype(np.float32)

        y_all_rn = x_rn[use_pos]
        u_a, s_a, _ = randomized_svd(y_all_rn - y_all_rn.mean(axis=0, keepdims=True), n_components=256, random_state=42)
        y_aux_tr = (u_a * s_a[None, :]).astype(np.float32)
        y_aux_tr = y_aux_tr / np.maximum(y_aux_tr.std(axis=0, keepdims=True), 1e-6)

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)
        n_use = len(meta_use)

        t_stok = torch.from_numpy(pk_tr["src_tok"]).to(device)
        t_sridge = torch.from_numpy(ridge_tr).to(device)
        t_smask = torch.from_numpy(pk_tr["src_mask"]).to(device)
        t_sw = torch.from_numpy(pk_tr["src_w"]).to(device)
        t_tgf = torch.from_numpy(pk_tr["tg_feat"]).to(device)
        t_cond = torch.from_numpy(pk_tr["base_cond"]).to(device)
        t_ulm = torch.from_numpy(pk_tr["u_lm"]).to(device)
        t_rstat = torch.from_numpy(rstat_tr).to(device)
        t_ycpx = torch.from_numpy(ycpx_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_nbry = torch.from_numpy(nbry_tr).to(device)
        t_nbrm = torch.from_numpy(nbrm_tr).to(device)
        t_nbrk = torch.from_numpy(nbrk_tr).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_ya = torch.from_numpy(y_aux_tr).to(device)
        t_w = torch.from_numpy(w_tr).to(device)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, ycpx_a, ytw_a, rstat_a, ny_a, nm_a, nk_a):
            net.eval()
            n_q = len(r_arr)

            def _run(idx_a, m_over):
                outs = []
                for st in range(0, len(idx_a), 256):
                    sub = idx_a[st : st + 256]
                    y_o, _, _, _ = net(
                        torch.from_numpy(pk["src_tok"][sub]).to(device),
                        torch.from_numpy(m_over[st : st + 256]).to(device),
                        torch.from_numpy(pk["src_w"][sub]).to(device),
                        torch.from_numpy(r_arr[sub]).to(device),
                        torch.from_numpy(ycpx_a[sub]).to(device),
                        torch.from_numpy(ytw_a[sub]).to(device),
                        torch.from_numpy(rstat_a[sub]).to(device),
                        torch.from_numpy(ny_a[sub]).to(device),
                        torch.from_numpy(nm_a[sub]).to(device),
                        torch.from_numpy(nk_a[sub]).to(device),
                        torch.from_numpy(pk["tg_feat"][sub]).to(device),
                        torch.from_numpy(pk["base_cond"][sub]).to(device),
                        torch.from_numpy(pk["u_lm"][sub]).to(device),
                    )
                    outs.append(y_o.float().cpu().numpy().astype(np.float64))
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
            seed_c = 47000 + fold_id * 71 + s_i * 173
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = SignMagRegimeNet(
                tok_dim=101, tg_dim=tg_emb.shape[1], cond_dim=pk_tr["base_cond"].shape[-1],
                n_scored=n_sc, d_model=256, n_heads=8, dropout=0.15,
            ).to(device)
            if fold_id == 0 and s_i == 0:
                print(f"SignMagRegimeNet params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.2e-4)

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
                    # Mild neighbor dropout (keep at least top-1)
                    nk_b = t_nbrk[idx].clone()
                    ndrop = (torch.rand_like(nk_b) >= 0.20).to(nk_b.dtype)
                    ndrop[:, 0] = 1.0
                    nk_b = nk_b * ndrop

                    opt.zero_grad(set_to_none=True)
                    y_o, s_log, m_h, a_p = model(
                        stok, sm, sw, t_sridge[idx],
                        t_ycpx[idx] * kc, t_ytw[idx] * kt, t_rstat[idx],
                        t_nbry[idx], t_nbrm[idx], nk_b,
                        t_tgf[idx], t_cond[idx], t_ulm[idx],
                    )
                    loss = sign_mag_regime_loss(
                        y_o, s_log, m_h, a_p, t_yn[idx], t_ym[idx], t_ya[idx], t_w[idx]
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    opt.step()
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

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, ycpx_va, ytw_va, rstat_va, nbry_va, nbrm_va, nbrk_va)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, ycpx_te, ytw_te, rstat_te, nbry_te, nbrm_te, nbrk_te)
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
        sc_t, pe_t = score_pearson(y_va_true, va_ens, tg_va, scored_genes)
        pl_f = {ln: round(float(pe_t[meta_va["line"].to_numpy() == ln].mean()), 5) for ln in SCORED_LINES}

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
        print(f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): full={sc_f:.5f} | {n_seeds}-seed SignMagRegime+TTA={sc_t:.5f} | {pl_f}", flush=True)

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

    print(f"\n=== Step 47 SignMagRegimeNet Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} SignMagRegime nets + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step47_gpu_sign_mag_regime_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_sign_mag_regime.json").write_text(
        json.dumps({"step47_sign_mag_regime": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-089_step47_gpu_sign_mag_regime.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

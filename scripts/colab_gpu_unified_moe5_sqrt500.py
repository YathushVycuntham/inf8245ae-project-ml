"""Modal / Kaggle GPU Trainer — Step 26c: Unified 5-Expert End-to-End MoE (+ sqrt(500) u_lm Fix + Retrieval + BioQuery).

Upgrades our highest-OOF standalone base model family (`Step 26b Unified4ExpertMoEResNet`, ~0.670)
with ALL THREE breakthroughs discovered in Steps 40b / 42 / 44:
  1. Unit-std `u_lm_500` (`* sqrt(500)` scale fix!) with bounded tanh systemic gate across ALL FIVE experts
     (fixing Step 26b's 22.36x under-scaled systemic-axis head while keeping clean 1D `u_lm` so RPE1 stays rock-solid).
  2. Fold-safe Complex-Neighbor (`y_cpx`) & Whitened-Twin (`y_tw`) retrieval priors + `ret_stats (6)` +
     `same_fam500` complex-membership indicator (strictly fold-isolated on train/val; `by_gene_full` ONLY for disjoint test.csv).
  3. NEW 5th Expert (`BioQueryGeneExpert`): FiLM-modulated per-output-gene MLP over
     `[g_out_feats (70), 6 src_ridge, y_ridge_agg, y_cpx, y_tw, same_fam500, b_tgt]` (81-d per gene!)
     combining Step 26b's FiLM-MoE inductive bias with Step 40b's per-source 500-gene biological query decoding.

Supports single-fold parallel execution via `MOE5_FOLDS` env var and checkpoints to
`experiments/oof/ckpt_step26c_unified_moe5/fold_{fold_id:02d}.npz`.
Matches `knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)` bit-for-bit.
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
import torch.nn.functional as F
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
    for root in (Path("/modal_data"), Path("/kaggle/input"), Path("data/raw")):
        if root.exists():
            for path in root.rglob("test.csv"):
                return path.parent
    raise FileNotFoundError("Could not locate test.csv under /modal_data, /kaggle/input, or data/raw.")


def extract_symbol_keys(sym: str) -> tuple[str, str, str]:
    s = str(sym).upper().strip()
    if not s or s == "NAN" or re.match(r"^ENSG\d+", s):
        return "", "", ""
    m_fam = re.match(r"^([A-Z]{2,}[A-Z0-9]*?)[0-9]+[A-Z0-9]*$", s)
    fam = m_fam.group(1) if m_fam and len(m_fam.group(1)) >= 2 else ""
    m_root = re.match(r"^([A-Z]{2,5})", s)
    root = m_root.group(1) if m_root and len(m_root.group(1)) >= 3 else ""
    coarse = s[:3] if len(s) >= 3 and s[:3].isalpha() else ""
    return fam, root, coarse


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
    x_imp_full: np.ndarray,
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
        bg: dict[str, dict[str, tuple[int, float]]],
        x_src: np.ndarray,
        is_train: bool,
    ) -> np.ndarray:
        out = np.zeros((len(meta_df), 6, n_sc), dtype=np.float32)
        for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
            t_ln, sg = str(t_line), str(g)
            recs = bg.get(sg)
            if not recs:
                continue
            for s_ln, (sr, _) in recs.items():
                if s_ln == t_ln:
                    continue
                if is_train and (s_ln, t_ln, sg) in loo_lookup:
                    out[i, a2i[s_ln]] = loo_lookup[(s_ln, t_ln, sg)]
                elif (s_ln, t_ln) in pair_wb:
                    wp, bp = pair_wb[(s_ln, t_ln)]
                    pred = x_src[sr] @ wp + bp
                    pc = pred - float(np.mean(pred))
                    out[i, a2i[s_ln]] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)
        return out

    return (
        pack_ridge(meta_use, by_gene, x_imp, is_train=True),
        pack_ridge(meta_va, by_gene, x_imp, is_train=False),
        pack_ridge(meta_te, by_gene_full, x_imp_full, is_train=False),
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


def build_same_family_matrix(
    meta_q: pd.DataFrame,
    scored_genes: list[str],
    gene_to_symbol: dict[str, str],
) -> np.ndarray:
    scored_keys = [extract_symbol_keys(gene_to_symbol.get(g, "")) for g in scored_genes]
    out = np.zeros((len(meta_q), len(scored_genes)), dtype=np.float32)
    for i, sym in enumerate(meta_q["target_symbol"].astype(str)):
        qf, qr, qc = extract_symbol_keys(sym)
        if not (qf or qr or qc):
            continue
        for j, (sf, sr, sc) in enumerate(scored_keys):
            if qf and sf and qf == sf:
                out[i, j] = 1.0
            elif qr and sr and qr == sr:
                out[i, j] = 0.65
            elif qc and sc and qc == sc:
                out[i, j] = 0.30
    return out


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
        # u_lm is unit-std (exact * sqrt(500) fix); bounded tanh prevents systemic blowup
        g_ulm = 0.35 * torch.tanh(self.c_head(torch.cat([b, cond], dim=-1)))
        y_sc = self.head_scored(b) + g_ulm * u_lm
        return y_sc, self.head_aux(b)


class BilinearGenePriorExpert(nn.Module):
    """Expert 4: Shared Bilinear Output Decoder over Output-Gene SVD Loadings + Baseline + Complex."""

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
        self.fam_mod = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.fam_mod[-1].weight)
        nn.init.zeros_(self.fam_mod[-1].bias)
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
        same_fam500: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.b2(self.b1(h, cond), cond)
        z = self.pert_latent(self.norm_out(h))
        g_key = self.gene_enc(g_out_feats)
        y_bilin = (z @ g_key.T) * self.scale + self.gene_bias
        b_tgt = cond[:, :6] @ b_line_out
        z_c = torch.cat([z, cond], dim=-1)
        g_ulm = 0.35 * torch.tanh(self.c_head(z_c))
        y_sc = y_bilin + self.base_mod(z_c) * b_tgt + 0.30 * torch.tanh(self.fam_mod(z_c)) * same_fam500 + g_ulm * u_lm
        return y_sc, self.head_aux(z)


class BioQueryGeneExpert(nn.Module):
    """Expert 5 (NEW): Fast FiLM-Modulated Per-Output-Gene Biological Query & Retrieval Expert.

    Decodes each of the 500 output genes via shared weights conditioned on:
      - Static gene SVD + 6-line baseline (70-d)
      - Dynamic per-source LOO-Ridge predictions (6-d) + pooled Ridge (1-d)
      - Complex-neighbor & Whitened-twin retrieved values (2-d)
      - Same-complex indicator + target-line baseline expression (2-d)
    Modulated across layers via FiLM from the perturbation context latent!
    """

    def __init__(
        self,
        pert_in_dim: int,
        cond_dim: int,
        gene_feat_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        d_pert: int = 192,
        d_gene: int = 112,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pert_enc = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(pert_in_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(384, d_pert),
            nn.LayerNorm(d_pert),
            nn.SiLU(),
        )
        self.gene_emb = nn.Parameter(torch.randn(1, n_scored, 16) * 0.02)
        in_g = gene_feat_dim + 16 + 11  # 70 + 16 + [6 src_ridge, r_clean, y_cpx, y_tw, same_fam, b_tgt]
        self.g_in = nn.Sequential(
            nn.LayerNorm(in_g),
            nn.Linear(in_g, d_gene),
            nn.GELU(),
        )
        self.film1 = nn.Linear(d_pert + cond_dim, 2 * d_gene)
        self.g_fc1 = nn.Sequential(
            nn.Linear(d_gene, d_gene),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.g_norm1 = nn.LayerNorm(d_gene)
        self.film2 = nn.Linear(d_pert + cond_dim, 2 * d_gene)
        self.g_fc2 = nn.Sequential(
            nn.Linear(d_gene, d_gene),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.g_norm2 = nn.LayerNorm(d_gene)
        self.g_head = nn.Linear(d_gene, 1)
        nn.init.zeros_(self.g_head.weight)
        nn.init.zeros_(self.g_head.bias)

        self.skip_scales = nn.Linear(d_pert + cond_dim, 3)  # [ridge, cpx, tw]
        self.c_head = nn.Sequential(
            nn.Linear(d_pert + cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.c_head[-1].weight)
        nn.init.zeros_(self.c_head[-1].bias)
        self.head_aux = nn.Linear(d_pert, aux_dim)

    def forward(
        self,
        x_pert: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
        ridge_per_src: torch.Tensor,
        line_mask: torch.Tensor,
        r_clean: torch.Tensor,
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        same_fam500: torch.Tensor,
        g_out_feats: torch.Tensor,
        b_line_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_sc = r_clean.shape
        zp = self.pert_enc(x_pert)
        zc = torch.cat([zp, cond], dim=-1)

        g_stat = g_out_feats.unsqueeze(0).expand(bsz, -1, -1)
        g_emb = self.gene_emb.expand(bsz, -1, -1)
        sr_m = (ridge_per_src * line_mask.unsqueeze(-1)).transpose(1, 2)  # [B, 500, 6]
        b_tgt = cond[:, :6] @ b_line_out  # [B, 500]
        dyn = torch.stack([r_clean, y_cpx, y_tw, same_fam500, b_tgt], dim=-1)  # [B, 500, 5]
        h = self.g_in(torch.cat([g_stat, g_emb, sr_m, dyn], dim=-1))

        g1, b1 = self.film1(zc).unsqueeze(1).chunk(2, dim=-1)
        h = h + self.g_fc1(self.g_norm1(h) * (1.0 + 0.3 * torch.tanh(g1)) + 0.3 * b1)
        g2, b2 = self.film2(zc).unsqueeze(1).chunk(2, dim=-1)
        h = h + self.g_fc2(self.g_norm2(h) * (1.0 + 0.3 * torch.tanh(g2)) + 0.3 * b2)
        delta = self.g_head(h).squeeze(-1)

        sc = F.softplus(self.skip_scales(zc))
        g_ulm = 0.35 * torch.tanh(self.c_head(zc))
        y_sc = (
            (0.75 + 0.30 * sc[:, 0:1]) * r_clean
            + 0.25 * sc[:, 1:2] * y_cpx
            + 0.18 * sc[:, 2:3] * y_tw
            + delta
            + g_ulm * u_lm
        )
        return y_sc, self.head_aux(zp)


class Unified5ExpertMoEResNet(nn.Module):
    """End-to-End 5-Expert MoE: SVD+Attn + Raw-6546 + LOO-Ridge+Ret + Bilinear + BioQuery."""

    def __init__(
        self,
        line_feat_dim: int,
        base_in_dim: int,
        raw_dim: int,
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
            nn.Linear(cond_dim + 71, d_attn),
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
            in_dim=raw_dim + 71 + cond_dim,
            cond_dim=cond_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=768,
            bottleneck_dim=384,
            dropout=0.15,
            in_dropout=0.55,
        )
        self.exp_ridge = SubspaceExpertTrunk(
            in_dim=3 * n_scored + 71 + cond_dim + d_attn,
            cond_dim=cond_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            hidden_dim=512,
            bottleneck_dim=256,
            dropout=0.15,
            in_dropout=0.25,
        )
        self.ridge_res_scale = nn.Parameter(torch.tensor(0.55))
        self.cpx_res_scale = nn.Parameter(torch.tensor(0.18))
        self.tw_res_scale = nn.Parameter(torch.tensor(0.12))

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
        self.exp_bioq = BioQueryGeneExpert(
            pert_in_dim=base_in_dim + d_attn,
            cond_dim=cond_dim,
            gene_feat_dim=gene_feat_dim,
            n_scored=n_scored,
            aux_dim=aux_dim,
            d_pert=192,
            d_gene=112,
            dropout=0.15,
        )

        self.router = nn.Sequential(
            nn.Linear(cond_dim + 71 + d_attn, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 5),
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
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        same_fam500: torch.Tensor,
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
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]:
        bsz = line_tokens.shape[0]
        k = (self.k_proj(line_tokens) + self.src_id_emb).view(bsz, 6, self.n_heads, self.d_head)
        v = self.v_proj(line_tokens).view(bsz, 6, self.n_heads, self.d_head)
        q = self.q_proj(torch.cat([cond, tg_prior], dim=-1)).view(bsz, 1, self.n_heads, self.d_head)

        logits = (q * k).sum(dim=-1) / (self.d_head**0.5)
        mask_2d = line_mask.unsqueeze(-1)
        logits = logits.masked_fill(mask_2d < 0.5, -1e4)
        attn = torch.softmax(logits, dim=1) * mask_2d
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

        r_clean = row_zscore_torch((w_pool.unsqueeze(-1) * ridge_per_src).sum(dim=1))
        r_in = r_clean + 0.08 * torch.randn_like(r_clean) if self.training else r_clean
        cpx_in = y_cpx + 0.06 * torch.randn_like(y_cpx) if self.training else y_cpx
        tw_in = y_tw + 0.06 * torch.randn_like(y_tw) if self.training else y_tw
        y3_delta, a3 = self.exp_ridge(
            torch.cat([r_in, cpx_in, tw_in, tg_prior, cond, ctx], dim=-1), cond, u_lm
        )
        y3 = (
            self.ridge_res_scale * r_clean
            + self.cpx_res_scale * y_cpx
            + self.tw_res_scale * y_tw
            + y3_delta
        )

        y4, a4 = self.exp_bilin(xb_ctx, cond, u_lm, g_out_feats, b_line_out, same_fam500)
        y5, a5 = self.exp_bioq(
            xb_ctx, cond, u_lm, ridge_per_src, line_mask, r_clean, y_cpx, y_tw,
            same_fam500, g_out_feats, b_line_out,
        )

        g = torch.softmax(self.router(torch.cat([cond, tg_prior, ctx], dim=-1)), dim=-1)
        y_moe = (
            g[:, 0:1] * row_zscore_torch(y1)
            + g[:, 1:2] * row_zscore_torch(y2)
            + g[:, 2:3] * row_zscore_torch(y3)
            + g[:, 3:4] * row_zscore_torch(y4)
            + g[:, 4:5] * row_zscore_torch(y5)
        )
        return y_moe, (y1, y2, y3, y4, y5), (a1, a2, a3, a4, a5)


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
    u_lm_500_unitstd: dict[str, np.ndarray],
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
        u_lm[i] = u_lm_500_unitstd[t_line]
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


def predict_moe5_jackknife(
    net: nn.Module,
    pack_t: list[torch.Tensor],
    ridge_t: torch.Tensor,
    cpx_t: torch.Tensor,
    tw_t: torch.Tensor,
    ret_t: torch.Tensor,
    fam_t: torch.Tensor,
    t_x_src: torch.Tensor,
    t_xm: torch.Tensor,
    t_raw_std: torch.Tensor,
    t_g_out: torch.Tensor,
    t_b_line_out: torch.Tensor,
    agg_svd_fn,
    use_bf16: bool,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    net.eval()
    n_rows = pack_t[0].shape[0]

    def fwd_all(slc: list[torch.Tensor]):
        pm_l = []
        pe_l: list[list[np.ndarray]] = [[] for _ in range(5)]
        with torch.no_grad():
            for cs in range(0, n_rows, chunk_size):
                ce = min(cs + chunk_size, n_rows)
                sub = [t[cs:ce] for t in slc]
                xb, cd, tk, lm = agg_svd_fn(sub, ret_t[cs:ce])
                raw_ps = t_x_src[sub[7]]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ym, ys, _ = net(
                        tk, lm, sub[2], raw_ps, ridge_t[cs:ce], cpx_t[cs:ce], tw_t[cs:ce],
                        fam_t[cs:ce], xb, sub[10], cd, sub[11], t_xm, t_raw_std, t_g_out, t_b_line_out,
                    )
                pm_l.append(ym.float().cpu().numpy().astype(np.float64))
                for k_e in range(5):
                    pe_l[k_e].append(ys[k_e].float().cpu().numpy().astype(np.float64))
        return row_zscore_np(np.vstack(pm_l)), tuple(row_zscore_np(np.vstack(pl)) for pl in pe_l)

    p_full, e_full = fwd_all(pack_t)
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
        p_d, _ = fwd_all(slc)
        w_d = np.where(has_s_t.cpu().numpy(), 1.0 / np.maximum(n_src_np, 1.0), 0.0)[:, None]
        p_sum += w_d * p_d
        w_sum += w_d
    return p_full, row_zscore_np(p_sum / w_sum), e_full


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"=== Step 26c Unified 5-Expert MoE (sqrt500+Retrieval+BioQuery) | device={device} bf16={use_bf16} ===", flush=True)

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

    # Fold-safe gene_id -> symbol lookup from official train/test metadata only
    gene_to_symbol: dict[str, str] = {}
    for g, s in zip(meta_df["target_gene"].astype(str), meta_df["target_symbol"].astype(str)):
        if s and s.upper() != "NAN":
            gene_to_symbol[g] = s
    for g, s in zip(test_df["target_gene"].astype(str), test_df["target_symbol"].astype(str)):
        if s and s.upper() != "NAN":
            gene_to_symbol.setdefault(g, s)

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
    line_mean_unit, u_lm_6546, u_lm_500_unitstd = {}, {}, {}
    for ln in lm_df.index:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)
        vc = v - float(np.mean(v))
        u_lm_6546[str(ln)] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx] - float(np.mean(v[scored_col_idx]))
        # Exact * sqrt(500) scale fix: unit-std across the 500 scored genes!
        u_lm_500_unitstd[str(ln)] = (v5 / max(float(np.std(v5)), 1e-8)).astype(np.float32)

    n_splits = 10
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=42)
    query_cols = ["line", "target_gene", "target_symbol"]
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    # Full training-pool lookup used STRICTLY for disjoint test.csv inference (zero CV leakage)
    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    full_line_rows: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
    for r_i, (ln, g, nc) in enumerate(
        zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])
    ):
        s_ln, s_g = str(ln), str(g)
        full_line_rows[s_ln].append(r_i)
        by_gene_full.setdefault(s_g, {})[s_ln] = (r_i, float(nc))
    x_imp_full = np.where(np.isnan(x_all), 0.0, x_all).astype(np.float64)
    for ln, rows in full_line_rows.items():
        if not rows:
            continue
        sub = x_all[rows]
        cnt = np.sum(~np.isnan(sub), axis=0)
        col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            x_imp_full[rows] = np.where(nan_m, col_m[None, :], sub)

    fold_env = os.environ.get("MOE5_FOLDS", "").strip()
    target_folds = [int(x) for x in fold_env.split(",") if x.strip()] if fold_env else list(range(n_splits))
    n_seeds = int(os.environ.get("MOE5_SEEDS", "8"))

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    ckpt_dir = out_dir / "ckpt_step26c_unified_moe5"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for fold_id in target_folds:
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
        x_src_norm_full = np.zeros_like(x_imp_full, dtype=np.float32)
        for ln, rows in full_line_rows.items():
            if rows:
                x_src_norm_full[rows] = (x_imp_full[rows] / line_rms[ln]).astype(np.float32)

        # Orthogonalized whitened basis for Complex-Neighbor & Whitened-Twin retrieval
        x_orth_tr = np.zeros_like(x_imp, dtype=np.float32)
        for ln, rows in line_rows.items():
            if not rows:
                continue
            mat = x_imp[rows] / line_rms[ln]
            mc = mat - np.mean(mat, axis=1, keepdims=True)
            u = u_lm_6546[ln]
            proj = (mc @ u)[:, None] * u[None, :]
            mo = mc - proj
            nrm = np.maximum(np.linalg.norm(mo, axis=1, keepdims=True), 1e-8)
            x_orth_tr[rows] = (mo / nrm).astype(np.float32)
        x_orth_full = np.zeros_like(x_imp_full, dtype=np.float32)
        for ln, rows in full_line_rows.items():
            if not rows:
                continue
            mat = x_imp_full[rows] / line_rms[ln]
            mc = mat - np.mean(mat, axis=1, keepdims=True)
            u = u_lm_6546[ln]
            proj = (mc @ u)[:, None] * u[None, :]
            mo = mc - proj
            nrm = np.maximum(np.linalg.norm(mo, axis=1, keepdims=True), 1e-8)
            x_orth_full[rows] = (mo / nrm).astype(np.float32)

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
            meta_use, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500_unitstd, tg_emb, gene_to_col,
        )
        va_pack = build_per_source_pack(
            meta_va, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500_unitstd, tg_emb, gene_to_col,
        )
        te_pack = build_per_source_pack(
            test_df[query_cols], by_gene_full, x_imp_full, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500_unitstd, tg_emb, gene_to_col,
        )
        tr_ridge, va_ridge, te_ridge = build_per_source_loo_ridge(
            meta_use, meta_va, test_df[query_cols], x_tr, x_imp, by_gene,
            x_imp_full, by_gene_full, scored_col_idx, scored_genes,
        )

        # Fold-safe Complex-Neighbor & Whitened-Twin retrieval
        y500_tr_z = row_zscore_np(x_imp[:, scored_col_idx]).astype(np.float32)
        y500_full_z = row_zscore_np(x_imp_full[:, scored_col_idx]).astype(np.float32)
        tr_cpx, tr_tw, tr_ret = build_complex_and_whitened_twins(
            meta_use, by_gene, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene, top_k=12
        )
        va_cpx, va_tw, va_ret = build_complex_and_whitened_twins(
            meta_va, by_gene, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene, top_k=12
        )
        te_cpx, te_tw, te_ret = build_complex_and_whitened_twins(
            test_df[query_cols], by_gene_full, x_orth_full, meta_df, y500_full_z, x_orth_full, by_gene_full, top_k=12
        )
        tr_fam = build_same_family_matrix(meta_use, scored_genes, gene_to_symbol)
        va_fam = build_same_family_matrix(meta_va, scored_genes, gene_to_symbol)
        te_fam = build_same_family_matrix(test_df[query_cols], scored_genes, gene_to_symbol)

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
        t_tr_cpx, t_va_cpx, t_te_cpx = (torch.from_numpy(a).to(device) for a in (tr_cpx, va_cpx, te_cpx))
        t_tr_tw, t_va_tw, t_te_tw = (torch.from_numpy(a).to(device) for a in (tr_tw, va_tw, te_tw))
        t_tr_ret, t_va_ret, t_te_ret = (torch.from_numpy(a).to(device) for a in (tr_ret, va_ret, te_ret))
        t_tr_fam, t_va_fam, t_te_fam = (torch.from_numpy(a).to(device) for a in (tr_fam, va_fam, te_fam))

        t_z_std = torch.from_numpy(z_std.astype(np.float32)).to(device)
        t_sk_std = torch.from_numpy(sk_std.astype(np.float32)).to(device)
        t_xm = torch.from_numpy(xm.astype(np.float32)).to(device)
        t_raw_std = torch.from_numpy(raw_std.astype(np.float32)).to(device)
        t_x_src = torch.from_numpy(x_src_norm).to(device)
        t_x_src_full = torch.from_numpy(x_src_norm_full).to(device)

        def agg_svd(pack_slice, ret_slice):
            sz, ssk, sw, srel, sst, stk, sm, _, loh, b3, tg, _ = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            z_a = (w_eff.unsqueeze(-1) * sz).sum(dim=1) / den / t_z_std
            sk_a = (w_eff.unsqueeze(-1) * ssk).sum(dim=1) / den / t_sk_std
            cd = torch.cat([loh, srel * sm, sst * sm, b3, ret_slice], dim=1)  # 6+6+6+3+6 = 27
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

        n_rows = len(meta_use)
        batch_size = 256
        epochs = 175
        cond_dim = 27

        va_full_seeds, va_tta_seeds, te_tta_seeds = [], [], []
        exp_seeds: list[list[np.ndarray]] = [[] for _ in range(5)]

        for s_idx in range(n_seeds):
            seed = 26042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            net = Unified5ExpertMoEResNet(
                line_feat_dim=100,
                base_in_dim=160 + len(scored_genes) + 71 + cond_dim,
                raw_dim=len(gene_cols),
                cond_dim=cond_dim,
                gene_feat_dim=70,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            if s_idx == 0 and fold_id == target_folds[0]:
                n_params = sum(p.numel() for p in net.parameters()) / 1e6
                print(f"Unified5ExpertMoEResNet params={n_params:.2f}M | n_seeds={n_seeds}", flush=True)

            swa_net = copy.deepcopy(net)
            swa_n = 0
            opt = torch.optim.AdamW(net.parameters(), lr=1.7e-3, weight_decay=0.13)

            for ep in range(1, epochs + 1):
                if ep <= 130:
                    lr_cur = 0.42e-3 + 0.5 * (1.7e-3 - 0.42e-3) * (
                        1.0 + math.cos(math.pi * (ep - 1) / 130.0)
                    )
                else:
                    lr_cur = 0.42e-3
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur

                net.train()
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    retb = t_tr_ret[idx]
                    xb, cdb, tkb, lmb = agg_svd(slc, retb)
                    raw_ps = t_x_src[slc[7]]
                    r_ps = t_tr_ridge[idx]
                    cpxb, twb, famb = t_tr_cpx[idx], t_tr_tw[idx], t_tr_fam[idx]
                    swb, tgb, ub = slc[2], slc[10], slc[11]
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]

                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xb2, cdb2, tkb2, lmb2 = agg_svd(slc2, t_tr_ret[j_g])
                        raw_ps2 = t_x_src[slc2[7]]
                        xb = lam * xb + (1.0 - lam) * xb2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        swb = lam * swb + (1.0 - lam) * slc2[2]
                        raw_ps = lam * raw_ps + (1.0 - lam) * raw_ps2
                        r_ps = lam * r_ps + (1.0 - lam) * t_tr_ridge[j_g]
                        cpxb = lam * cpxb + (1.0 - lam) * t_tr_cpx[j_g]
                        twb = lam * twb + (1.0 - lam) * t_tr_tw[j_g]
                        famb = lam * famb + (1.0 - lam) * t_tr_fam[j_g]
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        ym, (y1, y2, y3, y4, y5), (a1, a2, a3, a4, a5) = net(
                            tkb, lmb, swb, raw_ps, r_ps, cpxb, twb, famb,
                            xb, tgb, cdb, ub, t_xm, t_raw_std, t_g_out, t_b_line_out,
                        )
                    loss_m = masked_pearson_mse_loss(ym.float(), ytb, ynb, mb, wb, mse_weight=0.05)
                    loss_e = (
                        masked_pearson_mse_loss(y1.float(), ytb, ynb, mb, wb, mse_weight=0.10)
                        + masked_pearson_mse_loss(y2.float(), ytb, ynb, mb, wb, mse_weight=0.10)
                        + masked_pearson_mse_loss(y3.float(), ytb, ynb, mb, wb, mse_weight=0.10)
                        + masked_pearson_mse_loss(y4.float(), ytb, ynb, mb, wb, mse_weight=0.10)
                        + masked_pearson_mse_loss(y5.float(), ytb, ynb, mb, wb, mse_weight=0.10)
                    )
                    loss_aux = (
                        torch.mean((a1.float() - yab) ** 2)
                        + torch.mean((a2.float() - yab) ** 2)
                        + torch.mean((a3.float() - yab) ** 2)
                        + torch.mean((a4.float() - yab) ** 2)
                        + torch.mean((a5.float() - yab) ** 2)
                    )
                    loss = loss_m + 0.22 * loss_e + 0.10 * loss_aux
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

            p_va_f, p_va_t, e_va = predict_moe5_jackknife(
                swa_net, va_t, t_va_ridge, t_va_cpx, t_va_tw, t_va_ret, t_va_fam,
                t_x_src, t_xm, t_raw_std, t_g_out, t_b_line_out, agg_svd, use_bf16,
            )
            _, p_te_t, _ = predict_moe5_jackknife(
                swa_net, te_t, t_te_ridge, t_te_cpx, t_te_tw, t_te_ret, t_te_fam,
                t_x_src_full, t_xm, t_raw_std, t_g_out, t_b_line_out, agg_svd, use_bf16,
            )
            va_full_seeds.append(p_va_f)
            va_tta_seeds.append(p_va_t)
            te_tta_seeds.append(p_te_t)
            for k_e in range(5):
                exp_seeds[k_e].append(e_va[k_e])

        va_p_stack = np.stack(va_tta_seeds, axis=0)
        va_p = row_zscore_np(np.mean(va_p_stack, axis=0))
        var_p = np.mean(np.var(va_p_stack, axis=0), axis=1)
        te_fold = row_zscore_np(np.mean(np.stack(te_tta_seeds, axis=0), axis=0))

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_pf, _ = score_pearson(y_va_true, np.mean(va_full_seeds, axis=0), tg_va, scored_genes)
        sc_pt, pe_pt = score_pearson(y_va_true, va_p, tg_va, scored_genes)
        sc_exps = [
            score_pearson(y_va_true, np.mean(exp_seeds[k_e], axis=0), tg_va, scored_genes)[0]
            for k_e in range(5)
        ]
        per_ln = {ln: round(float(pe_pt[meta_va["line"].to_numpy() == ln].mean()), 5) for ln in SCORED_LINES}

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        np.savez_compressed(
            ckpt_dir / f"fold_{fold_id:02d}.npz",
            val_idx=va_idx,
            fold_ids=np.full(len(va_idx), fold_id, dtype=np.int64),
            k_scored=k_sc_va,
            va_ens=va_p.astype(np.float32),
            var_va=var_p.astype(np.float32),
            te_fold=te_fold.astype(np.float32),
        )
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"MoE5={sc_pf:.5f} (TTA={sc_pt:.5f}) | "
            f"E1={sc_exps[0]:.5f} E2={sc_exps[1]:.5f} E3={sc_exps[2]:.5f} "
            f"E4={sc_exps[3]:.5f} E5_BioQ={sc_exps[4]:.5f} | {per_ln}",
            flush=True,
        )

    # Assemble if all 10 checkpoints exist
    if all((ckpt_dir / f"fold_{f:02d}.npz").exists() for f in range(n_splits)):
        vi_l, fi_l, ks_l, oof_l, var_l = [], [], [], [], []
        te_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
        for f in range(n_splits):
            ck = np.load(ckpt_dir / f"fold_{f:02d}.npz")
            vi_l.append(ck["val_idx"])
            fi_l.append(ck["fold_ids"])
            ks_l.append(ck["k_scored"])
            oof_l.append(ck["va_ens"].astype(np.float64))
            var_l.append(ck["var_va"].astype(np.float64))
            te_accum += ck["te_fold"].astype(np.float64) / n_splits
        all_vi = np.concatenate(vi_l)
        order = np.argsort(all_vi)
        all_vi = all_vi[order]
        oof_all = np.vstack(oof_l)[order]
        y_oof = x_all[all_vi][:, scored_col_idx].astype(np.float64)
        meta_oof = meta_df.iloc[all_vi].reset_index(drop=True)
        sc_all, pe_all = score_pearson(y_oof, oof_all, meta_oof["target_gene"].tolist(), scored_genes)
        per_line = {ln: float(np.mean(pe_all[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES}
        print(f"\n=== Step 26c Unified 5-Expert MoE 10-Fold Complete ({time.time() - t0:.1f}s) ===", flush=True)
        print(f"Step 26c (Unified5ExpertMoE + sqrt500 + Retrieval + BioQuery): {sc_all:.5f} | {per_line}", flush=True)
        np.savez_compressed(
            out_dir / "step26c_gpu_unified_moe5_sqrt500_source_only_cross_line_10fold.npz",
            val_idx=all_vi,
            preds=oof_all.astype(np.float32),
            pred_var=np.concatenate(var_l)[order].astype(np.float32),
            fold_ids=np.concatenate(fi_l)[order],
            k_scored=np.concatenate(ks_l)[order],
        )
        sub_df = pd.concat(
            [test_df[["id"]].reset_index(drop=True), pd.DataFrame(row_zscore_np(te_accum).astype(np.float32), columns=scored_genes)],
            axis=1,
        )
        sub_df.to_csv(out_dir / "SUB-083_step26c_gpu_unified_moe5_sqrt500.csv", index=False)


if __name__ == "__main__":
    main()

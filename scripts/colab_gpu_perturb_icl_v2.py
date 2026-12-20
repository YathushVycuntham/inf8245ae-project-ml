"""Colab / Kaggle GPU Trainer — Step 39: RetrievalICLTransformer (In-Context Retrieval Transformer).

A genuinely orthogonal, fast (25-token!) Transformer architecture purpose-built for Perturb-seq:
  - For every query (target_line L, target_gene g), retrieves Top-K=24 observed neighbor
    perturbations directly from ``target_line L`` inside the training bank (strictly excluding
    validation fold rows & query gene g; leave-one-out on train; full 8,497-row train bank +
    ``by_gene_full`` cross-line lookup at test time).
  - Combines 4 strictly-competition-data retrieval signals:
      1. 3-level ``target_symbol`` protein-complex hierarchy (fine / root / coarse)
      2. Cross-line 6,546-gene WLS cosine similarity (raw & u_lm-orthogonal) across OTHER lines
      3. Exact-LOO Pairwise Ridge prediction similarity
      4. 6-line ``baseline_expression.csv`` profile similarity (lineage-TF matching!)
  - Feeds 25 tokens [Query, Neighbor_1 .. Neighbor_24] into a 4-layer Pre-LN Transformer
    Encoder (d_model=256, 8 heads) with edge-feature conditioning so the Transformer sees:
      * Each neighbor's observed target-line response z_y_nb (128-d pathway basis)
      * Each neighbor's exact-LOO Ridge prediction z_ridge_nb
      * Each neighbor's exact local residual (z_y_nb - z_ridge_nb) in target_line L!
      * Intra-neighborhood coherence via neighbor-to-neighbor self-attention!
  - Outputs via Dual Zero-Bottleneck 500-Gene Heads:
      1. Pointer/Copy Cross-Attention directly over the 24 neighbors' FULL 500-gene y_z
         and full 500-gene local Ridge residual (y_z - y_ridge)
      2. Contextualized 500-gene residual MLP + 6-line Cross-Attention + Exact-LOO Ridge
         skip + explicit 1D u_lm head + 256-d SVD auxiliary supervision.
  - Trains with BioAug + Context Token Dropout + Line-Subset Dropout + SWA + fp16 Tensor
    Cores + per-fold checkpointing (``ICL_FOLDS`` env var) + Jackknife TTA.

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
    meta_tr_all: pd.DataFrame,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 6-source exact-LOO Ridge arrays for (meta_tr_all, meta_use, meta_va, meta_te)."""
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

    def pack_ridge(
        mdf: pd.DataFrame,
        bg: dict[str, dict[str, tuple[int, float]]],
        x_src_mat: np.ndarray,
        is_train: bool,
    ) -> np.ndarray:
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
        pack_ridge(meta_tr_all, by_gene_tr, x_imp_tr, is_train=True),
        pack_ridge(meta_use, by_gene_tr, x_imp_tr, is_train=True),
        pack_ridge(meta_va, by_gene_tr, x_imp_tr, is_train=False),
        pack_ridge(meta_te, by_gene_full, x_imp_full, is_train=False),
    )


def pool_ridge_np(src_ridge: np.ndarray, src_w: np.ndarray, src_mask: np.ndarray) -> np.ndarray:
    w = src_w * src_mask
    den = np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    pooled = np.sum(w[:, :, None] * src_ridge, axis=1) / den
    return row_zscore_np(pooled).astype(np.float32)


def fit_fold_bases(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    scored_col_idx: np.ndarray,
    tg_rank: int = 64,
    tok_rank: int = 96,
    lat_rank: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_rn = np.zeros_like(x_imp, dtype=np.float64)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
    _, s_t, vt_tok = randomized_svd(x_rn_c, n_components=tok_rank, random_state=seed)
    v_gene = vt_tok[:tg_rank].T * np.sqrt(np.maximum(s_t[:tg_rank], 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)

    # 128-d orthonormal target pathway basis on 500 scored genes (for ICL neighbor tokens)
    y500_z = row_zscore_np(x_imp[:, scored_col_idx])
    _, _, vt_lat = randomized_svd(y500_z, n_components=lat_rank, random_state=seed + 3)

    # 256-d auxiliary SVD basis on all 6,546 genes
    _, _, vt_aux = randomized_svd(x_rn_c, n_components=256, random_state=seed + 7)

    b_mat = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T  # [6546, 6]
    b_z = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(b_mat.std(axis=0, keepdims=True), 1e-6)
    tg_emb = np.hstack([v_gene, b_z, np.ones((x_imp.shape[1], 1), dtype=np.float64)]).astype(np.float32)
    return tg_emb, b_mat, vt_tok.astype(np.float32), vt_lat.astype(np.float32), vt_aux.astype(np.float32)


def build_query_pack(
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
    r_tok = vt_tok.shape[0]
    n_sc = len(scored_col_idx)

    src_tok = np.zeros((n_rows, 6, r_tok + 5), dtype=np.float32)  # +1 for baseline_src(g)!
    src_mask = np.zeros((n_rows, 6), dtype=np.float32)
    src_w = np.zeros((n_rows, 6), dtype=np.float32)
    src_raw500 = np.zeros((n_rows, 6, n_sc), dtype=np.float32)
    tg_feat = np.zeros((n_rows, tg_emb.shape[1]), dtype=np.float32)
    line_oh = np.zeros((n_rows, 6), dtype=np.float32)
    base_feats = np.zeros((n_rows, 5), dtype=np.float32)  # tgt, mean, tgt-mean, tgt-src_mean, max_src
    u_lm = np.zeros((n_rows, n_sc), dtype=np.float32)
    xm_flat = x_mean.ravel()

    for i, (t_line, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
        t_ln, sg = str(t_line), str(g)
        ti = a2i[t_ln]
        line_oh[i, ti] = 1.0
        u_lm[i] = u_lm_500[t_ln]

        col = gene_to_col.get(sg)
        b_tgt = 0.0
        b_mean = 0.0
        if col is not None:
            tg_feat[i] = tg_emb[col]
            b_tgt = float(baseline_log[t_ln][col])
            b_mean = float(np.mean(b_mat[col]))
        else:
            tg_feat[i, -1] = 0.0

        recs = by_gene.get(sg, {})
        b_srcs = []
        for s_ln, (sr, nc) in recs.items():
            if s_ln == t_ln:
                continue
            si = a2i[s_ln]
            w = float(nc) / (float(nc) + 30.0)
            v_norm = x_imp[sr] / line_rms[s_ln]
            v5 = v_norm[scored_col_idx]
            v5c = v5 - float(np.mean(v5))
            src_raw500[i, si] = (v5c / max(float(np.std(v5c)), 1e-8)).astype(np.float32)
            b_s = float(baseline_log[s_ln][col]) if col is not None else 0.0
            b_srcs.append(b_s)
            src_tok[i, si, :r_tok] = ((v_norm - xm_flat) @ vt_tok.T).astype(np.float32)
            src_tok[i, si, r_tok:] = (
                math.log1p(float(nc)) / 7.0,
                math.log1p(float(np.sqrt(np.mean(v_norm * v_norm)))),
                float(np.dot(v_norm, u_lm_6546[s_ln])),
                w,
                b_s / 5.0,
            )
            src_mask[i, si] = 1.0
            src_w[i, si] = w

        b_src_mean = float(np.mean(b_srcs)) if b_srcs else b_mean
        b_src_max = float(np.max(b_srcs)) if b_srcs else b_mean
        base_feats[i] = (
            b_tgt / 5.0,
            b_mean / 5.0,
            (b_tgt - b_mean) / 5.0,
            (b_tgt - b_src_mean) / 5.0,
            b_src_max / 5.0,
        )

    k_obs = src_mask.sum(axis=1, keepdims=True)
    mean_lnc = (src_tok[:, :, r_tok] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
    mean_rms = (src_tok[:, :, r_tok + 1] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
    base_cond = np.hstack([line_oh, base_feats, src_mask, k_obs / 5.0, mean_lnc, mean_rms]).astype(np.float32)
    return {
        "src_tok": src_tok,
        "src_raw500": src_raw500,
        "src_mask": src_mask,
        "src_w": src_w,
        "tg_feat": tg_feat,
        "base_cond": base_cond,
        "u_lm": u_lm,
    }


def build_icl_retrieval_pack(
    q_meta: pd.DataFrame,
    q_ridge_pool: np.ndarray,
    bank_meta: pd.DataFrame,
    bank_yz500: np.ndarray,
    bank_ridge_pool: np.ndarray,
    bank_has_ridge: np.ndarray,
    x_unit_q: np.ndarray,
    x_orth_q: np.ndarray,
    ln_src_q: np.ndarray,
    tg_src_q: np.ndarray,
    w_src_q: np.ndarray,
    x_unit_b: np.ndarray,
    x_orth_b: np.ndarray,
    ln_src_b: np.ndarray,
    tg_src_b: np.ndarray,
    w_src_b: np.ndarray,
    b_mat_norm: np.ndarray,
    gene_to_col: dict[str, int],
    k_nb: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retrieve Top-K=24 observed same-target-line neighbor indices + edge features (strictly != self gene!)."""
    n_q = len(q_meta)
    q_lines = q_meta["line"].astype(str).to_numpy()
    q_genes = q_meta["target_gene"].astype(str).to_numpy()
    q_syms = q_meta["target_symbol"].astype(str).to_numpy()

    b_lines = bank_meta["line"].astype(str).to_numpy()
    b_genes = bank_meta["target_gene"].astype(str).to_numpy()
    b_syms = bank_meta["target_symbol"].astype(str).to_numpy()
    b_nc = bank_meta["n_cells"].to_numpy(dtype=np.float64)
    b_w = (b_nc / (b_nc + 30.0)).astype(np.float32)
    b_lnc = (np.log1p(b_nc) / 7.0).astype(np.float32)

    q_keys = [extract_symbol_keys(s) for s in q_syms]
    b_keys = [extract_symbol_keys(s) for s in b_syms]
    q_kf = np.array([k[0] for k in q_keys])
    q_kr = np.array([k[1] for k in q_keys])
    q_kc = np.array([k[2] for k in q_keys])
    b_kf = np.array([k[0] for k in b_keys])
    b_kr = np.array([k[1] for k in b_keys])
    b_kc = np.array([k[2] for k in b_keys])

    all_u_genes = np.unique(np.concatenate([q_genes, b_genes, tg_src_q, tg_src_b]))
    g2u = {g: i for i, g in enumerate(all_u_genes)}
    n_u = len(all_u_genes)
    q_gu = np.array([g2u[g] for g in q_genes], dtype=np.int64)
    b_gu = np.array([g2u[g] for g in b_genes], dtype=np.int64)
    sq_gu = np.array([g2u[g] for g in tg_src_q], dtype=np.int64)
    sb_gu = np.array([g2u[g] for g in tg_src_b], dtype=np.int64)

    q_col = np.array([gene_to_col.get(g, -1) for g in q_genes], dtype=np.int64)
    b_col = np.array([gene_to_col.get(g, -1) for g in b_genes], dtype=np.int64)

    nb_idx = np.zeros((n_q, k_nb), dtype=np.int64)
    nb_mask = np.zeros((n_q, k_nb), dtype=np.float32)
    nb_edge = np.zeros((n_q, k_nb, 10), dtype=np.float32)

    for ln in ALL_LINES:
        q_pos = np.where(q_lines == ln)[0]
        b_pos = np.where(b_lines == ln)[0]
        if len(q_pos) == 0 or len(b_pos) == 0:
            continue

        other_lines = [ol for ol in ALL_LINES if ol != ln]
        n_ql, n_bl = len(q_pos), len(b_pos)
        s_raw_num = np.zeros((n_ql, n_bl), dtype=np.float32)
        s_ort_num = np.zeros((n_ql, n_bl), dtype=np.float32)
        s_den = np.zeros((n_ql, n_bl), dtype=np.float32)

        for ol in other_lines:
            rq_rows = np.where(ln_src_q == ol)[0]
            rb_rows = np.where(ln_src_b == ol)[0]
            if len(rq_rows) == 0 or len(rb_rows) == 0:
                continue
            gq_map = np.full(n_u, -1, dtype=np.int64)
            gq_map[sq_gu[rq_rows]] = rq_rows
            gb_map = np.full(n_u, -1, dtype=np.int64)
            gb_map[sb_gu[rb_rows]] = rb_rows

            rq = gq_map[q_gu[q_pos]]
            rb = gb_map[b_gu[b_pos]]
            mq = rq >= 0
            mb = rb >= 0
            if not (np.any(mq) and np.any(mb)):
                continue
            wp = np.sqrt(w_src_q[rq[mq]]).astype(np.float32)[:, None] * np.sqrt(w_src_b[rb[mb]]).astype(np.float32)[None, :]
            s_raw_num[np.ix_(mq, mb)] += wp * (x_unit_q[rq[mq]] @ x_unit_b[rb[mb]].T)
            s_ort_num[np.ix_(mq, mb)] += wp * (x_orth_q[rq[mq]] @ x_orth_b[rb[mb]].T)
            s_den[np.ix_(mq, mb)] += wp

        sim_xl_raw = np.where(s_den > 0, s_raw_num / np.maximum(s_den, 1e-6), 0.0)
        sim_xl_ort = np.where(s_den > 0, s_ort_num / np.maximum(s_den, 1e-6), 0.0)

        # Ridge prediction cosine similarity (query ridge vs bank observed yz500 AND bank ridge!)
        sim_q_by = ((q_ridge_pool[q_pos] @ bank_yz500[b_pos].T) / float(bank_yz500.shape[1])).astype(np.float32)
        sim_q_br = ((q_ridge_pool[q_pos] @ bank_ridge_pool[b_pos].T) / float(bank_yz500.shape[1])).astype(np.float32)

        # Baseline expression profile cosine similarity (catches lineage-specific TFs!)
        sim_base = np.zeros((n_ql, n_bl), dtype=np.float32)
        cq = q_col[q_pos]
        cb = b_col[b_pos]
        mqc = cq >= 0
        mbc = cb >= 0
        if np.any(mqc) and np.any(mbc):
            sim_base[np.ix_(mqc, mbc)] = b_mat_norm[cq[mqc]] @ b_mat_norm[cb[mbc]].T

        mf = ((q_kf[q_pos, None] != "") & (q_kf[q_pos, None] == b_kf[None, b_pos])).astype(np.float32)
        mr = ((q_kr[q_pos, None] != "") & (q_kr[q_pos, None] == b_kr[None, b_pos])).astype(np.float32)
        mc = ((q_kc[q_pos, None] != "") & (q_kc[q_pos, None] == b_kc[None, b_pos])).astype(np.float32)

        # Composite leak-free retrieval score
        score = (
            1.40 * mf
            + 1.00 * mr
            + 0.35 * mc
            + 0.90 * sim_xl_raw
            + 0.60 * sim_xl_ort
            + 0.55 * sim_q_by
            + 0.25 * sim_q_br
            + 0.15 * sim_base
        )
        same_g = q_genes[q_pos, None] == b_genes[None, b_pos]
        score = np.where(same_g, -1e9, score)

        k_eff = min(k_nb, max(n_bl - 1, 1))
        part = np.argpartition(-score, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_arange = np.arange(n_ql)[:, None]
        part_scores = score[row_arange, part]
        ord_k = np.argsort(-part_scores, axis=1)
        top_loc = part[row_arange, ord_k]
        top_sc = part_scores[row_arange, ord_k]

        valid_k = top_sc > -1e8
        top_bank = b_pos[top_loc]
        nb_idx[q_pos, :k_eff] = np.where(valid_k, top_bank, 0)
        nb_mask[q_pos, :k_eff] = valid_k.astype(np.float32)

        nb_edge[q_pos, :k_eff, 0] = sim_xl_raw[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 1] = sim_xl_ort[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 2] = sim_q_by[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 3] = sim_q_br[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 4] = sim_base[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 5] = mf[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 6] = mr[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 7] = mc[row_arange, top_loc]
        nb_edge[q_pos, :k_eff, 8] = b_w[top_bank]
        nb_edge[q_pos, :k_eff, 9] = b_lnc[top_bank] * bank_has_ridge[top_bank]

    return nb_idx, nb_mask, nb_edge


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


class PreLNTransformerBlock(nn.Module):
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

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor,
        edge_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if edge_bias is not None:
            logits = logits + edge_bias
        # Mask invalid context tokens
        mask_b = key_mask[:, None, None, :] < 0.5
        logits = logits.masked_fill(mask_b, -1e4)
        attn = self.drop(torch.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class RetrievalICLTransformer(nn.Module):
    """25-Token In-Context Retrieval Transformer with Zero-Bottleneck 500-Gene Pointer Attention."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        cond_dim: int,
        lat_dim: int = 128,
        n_scored: int = 500,
        aux_dim: int = 256,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # 6-line Cross-Attention encoder for the query's OTHER-line observations
        self.src_id_emb = nn.Parameter(torch.randn(1, 6, 128) * 0.02)
        self.src_proj = nn.Linear(tok_dim, 128)
        self.src_q = nn.Linear(cond_dim + tg_dim, 128)
        self.src_out = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU())

        # Query token embedding (Token 0)
        q_in_dim = 128 + lat_dim + n_scored + tg_dim + cond_dim
        self.query_proj = nn.Sequential(
            nn.LayerNorm(q_in_dim),
            nn.Linear(q_in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.role_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)

        # Neighbor token embedding (Tokens 1..K): [z_y_nb, z_ridge_nb, z_res_nb, edge(10)]
        nb_in_dim = 3 * lat_dim + 10
        self.nb_proj = nn.Sequential(
            nn.LayerNorm(nb_in_dim),
            nn.Linear(nb_in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Edge-bias MLP injecting pairwise similarity/complex features into Query->Neighbor attention
        self.edge_bias_mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

        self.blocks = nn.ModuleList([PreLNTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)

        # Zero-bottleneck 500-gene Pointer/Copy Attention heads (copy y_z AND copy local Ridge residual!)
        self.ptr_q = nn.Linear(d_model, d_model)
        self.ptr_k_y = nn.Linear(d_model, d_model)
        self.ptr_k_res = nn.Linear(d_model, d_model)
        self.ptr_edge_y = nn.Linear(10, 1)
        self.ptr_edge_res = nn.Linear(10, 1)

        self.gate_head = nn.Sequential(
            nn.Linear(d_model + cond_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),  # [g_copy_y, g_copy_res, g_ulm]
        )
        nn.init.zeros_(self.gate_head[-1].weight)
        self.gate_head[-1].bias.data = torch.tensor([-1.8, -2.0, 0.0])

        # Contextualized residual 500-gene decoder + 256-d auxiliary SVD head
        self.dec_500 = nn.Sequential(
            nn.Linear(d_model + 128 + cond_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_scored),
        )
        nn.init.zeros_(self.dec_500[-1].weight)
        nn.init.zeros_(self.dec_500[-1].bias)
        self.ridge_gate = nn.Linear(d_model + 128 + cond_dim, 6)
        self.raw_gate = nn.Linear(d_model + 128 + cond_dim, 6)
        self.dec_aux = nn.Sequential(
            nn.Linear(d_model + 128, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, aux_dim),
        )
        self.ridge_scale = nn.Parameter(torch.tensor(0.90))
        self.raw_scale = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        src_tok: torch.Tensor,       # [B, 6, tok_dim]
        src_raw500: torch.Tensor,    # [B, 6, 500]
        src_mask: torch.Tensor,      # [B, 6]
        src_w: torch.Tensor,         # [B, 6]
        src_ridge: torch.Tensor,     # [B, 6, 500]
        tg_feat: torch.Tensor,       # [B, tg_dim]
        base_cond: torch.Tensor,     # [B, cond_dim]
        u_lm: torch.Tensor,          # [B, 500]
        nb_yz500: torch.Tensor,      # [B, K, 500]
        nb_ridge500: torch.Tensor,   # [B, K, 500]
        nb_zy: torch.Tensor,         # [B, K, lat_dim] (precomputed!)
        nb_zr: torch.Tensor,         # [B, K, lat_dim] (precomputed!)
        nb_edge: torch.Tensor,       # [B, K, 10]
        nb_mask: torch.Tensor,       # [B, K]
        vt_lat: torch.Tensor,        # [lat_dim, 500]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k_nb, _ = nb_yz500.shape

        # 1. Pool query's cross-line Ridge & raw500 with current src_mask
        w_eff = src_w * src_mask
        w_den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-6)
        w_norm = w_eff / w_den
        y_ridge = row_zscore_torch((w_norm.unsqueeze(-1) * src_ridge).sum(dim=1))
        y_raw = row_zscore_torch((w_norm.unsqueeze(-1) * src_raw500).sum(dim=1))
        z_q_ridge = torch.matmul(y_ridge, vt_lat.T)

        # 2. 6-line Cross-Attention summary
        k_s = self.src_proj(src_tok) + self.src_id_emb
        q_s = self.src_q(torch.cat([base_cond, tg_feat], dim=-1)).unsqueeze(1)
        a_logits = torch.matmul(q_s, k_s.transpose(-2, -1)).squeeze(1) / math.sqrt(128.0)
        a_logits = a_logits + torch.log(w_eff.clamp(min=1e-6))
        a_logits = a_logits.masked_fill(src_mask < 0.5, -1e4)
        a_s = torch.softmax(a_logits, dim=-1)
        ctx_src = self.src_out(torch.matmul(a_s.unsqueeze(1), k_s).squeeze(1))

        # 3. Build 25-token sequence [Query, Neighbor_1 .. Neighbor_K]
        t_q = self.query_proj(torch.cat([ctx_src, z_q_ridge, y_raw, tg_feat, base_cond], dim=-1)) + self.role_emb[0]
        z_nb_res = nb_zy - nb_zr
        t_nb = self.nb_proj(torch.cat([nb_zy, nb_zr, z_nb_res, nb_edge], dim=-1)) + self.role_emb[1]

        seq = torch.cat([t_q.unsqueeze(1), t_nb], dim=1)  # [B, 1+K, D]
        seq_mask = torch.cat([torch.ones((b, 1), device=seq.device, dtype=seq.dtype), nb_mask], dim=1)

        # Query->Neighbor edge bias in attention logits
        eb = self.edge_bias_mlp(nb_edge).permute(0, 2, 1)  # [B, H, K]
        edge_bias = torch.zeros((b, self.n_heads, 1 + k_nb, 1 + k_nb), device=seq.device, dtype=eb.dtype)
        edge_bias[:, :, 0, 1:] = eb
        edge_bias[:, :, 1:, 0] = eb

        for blk in self.blocks:
            seq = blk(seq, seq_mask, edge_bias)
        seq = self.norm_out(seq)
        h_q = seq[:, 0]      # [B, D]
        h_nb = seq[:, 1:]    # [B, K, D]

        # 4. Zero-Bottleneck 500-Gene Pointer / Copy Cross-Attention over the 24 neighbors!
        pq = self.ptr_q(h_q).unsqueeze(1)  # [B, 1, D]
        logits_y = (torch.matmul(pq, self.ptr_k_y(h_nb).transpose(-2, -1)).squeeze(1) / math.sqrt(self.d_model)) + self.ptr_edge_y(nb_edge).squeeze(-1)
        logits_r = (torch.matmul(pq, self.ptr_k_res(h_nb).transpose(-2, -1)).squeeze(1) / math.sqrt(self.d_model)) + self.ptr_edge_res(nb_edge).squeeze(-1)

        # Include a learned "null/abstain" slot (logit=0) so if NO neighbor is relevant, pointer copies 0!
        nb_invalid = nb_mask < 0.5
        logits_y = logits_y.masked_fill(nb_invalid, -1e4)
        logits_r = logits_r.masked_fill(nb_invalid, -1e4)
        null_logit = torch.zeros((b, 1), device=seq.device, dtype=logits_y.dtype)
        alpha_y = torch.softmax(torch.cat([logits_y, null_logit], dim=-1), dim=-1)[:, :k_nb]
        alpha_r = torch.softmax(torch.cat([logits_r, null_logit], dim=-1), dim=-1)[:, :k_nb]

        y_copy = torch.sum(alpha_y.unsqueeze(-1) * nb_yz500, dim=1)
        y_res_copy = torch.sum(alpha_r.unsqueeze(-1) * (nb_yz500 - nb_ridge500), dim=1)

        gates = self.gate_head(torch.cat([h_q, base_cond], dim=-1))
        g_copy_y = torch.sigmoid(gates[:, 0:1])
        g_copy_r = torch.sigmoid(gates[:, 1:2])
        # CRITICAL SCALE FIX: u_lm is unit-norm (std = 1/sqrt(500)); multiply by sqrt(500) so u_lm can flip systemic sign!
        g_ulm = 0.25 * torch.tanh(gates[:, 2:3]) * math.sqrt(500.0)

        # Learned context-conditioned per-source Ridge & Raw gating
        dec_in = torch.cat([h_q, ctx_src, base_cond], dim=-1)
        pad_src = src_mask < 0.5
        lr_g = (self.ridge_gate(dec_in) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wr_g = torch.softmax(lr_g, dim=-1) * src_mask
        wr_g = wr_g / wr_g.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_ridge_g = row_zscore_torch((wr_g.unsqueeze(-1) * src_ridge).sum(dim=1))

        lx_g = (self.raw_gate(dec_in) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wx_g = torch.softmax(lx_g, dim=-1) * src_mask
        wx_g = wx_g / wx_g.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_raw_g = row_zscore_torch((wx_g.unsqueeze(-1) * src_raw500).sum(dim=1))

        # 5. Final fused 500-gene prediction + 256-d aux
        y_dec = self.dec_500(dec_in)
        y_out = (
            self.ridge_scale * y_ridge_g
            + self.raw_scale * y_raw_g
            + y_dec
            + g_copy_y * y_copy
            + g_copy_r * y_res_copy
            + g_ulm * u_lm
        )
        y_aux = self.dec_aux(torch.cat([h_q, ctx_src], dim=-1))
        return y_out, y_aux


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
    if mse_weight > 0.0:
        p_z = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
        y_z = y_norm * mask
        l_mse = (((p_z - y_z) ** 2) * mask).sum(dim=1) / cnt.squeeze(1)
        loss_row = l_pear + mse_weight * l_mse
    else:
        loss_row = l_pear
    return (loss_row * row_w).sum() / row_w.sum().clamp(min=1e-6)


@torch.no_grad()
def predict_icl_jackknife(
    model: RetrievalICLTransformer,
    pack: dict[str, np.ndarray],
    src_ridge: np.ndarray,
    nb_idx: np.ndarray,
    nb_mask: np.ndarray,
    nb_edge: np.ndarray,
    t_bank_yz: torch.Tensor,
    t_bank_ridge: torch.Tensor,
    t_bank_zy: torch.Tensor,
    t_bank_zr: torch.Tensor,
    vt_lat_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(src_ridge)

    def _run(idx_arr: np.ndarray, mask_override: np.ndarray) -> np.ndarray:
        outs = []
        for st in range(0, len(idx_arr), batch_size):
            sub = idx_arr[st : st + batch_size]
            nb_i = torch.from_numpy(nb_idx[sub]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                p_out, _ = model(
                    torch.from_numpy(pack["src_tok"][sub]).to(device),
                    torch.from_numpy(pack["src_raw500"][sub]).to(device),
                    torch.from_numpy(mask_override[st : st + batch_size]).to(device),
                    torch.from_numpy(pack["src_w"][sub]).to(device),
                    torch.from_numpy(src_ridge[sub]).to(device),
                    torch.from_numpy(pack["tg_feat"][sub]).to(device),
                    torch.from_numpy(pack["base_cond"][sub]).to(device),
                    torch.from_numpy(pack["u_lm"][sub]).to(device),
                    t_bank_yz[nb_i],
                    t_bank_ridge[nb_i],
                    t_bank_zy[nb_i],
                    t_bank_zr[nb_i],
                    torch.from_numpy(nb_edge[sub]).to(device),
                    torch.from_numpy(nb_mask[sub]).to(device),
                    vt_lat_t,
                )
            outs.append(p_out.float().cpu().numpy().astype(np.float64))
        return row_zscore_np(np.vstack(outs))

    base_mask = pack["src_mask"]
    p_full = _run(np.arange(n), base_mask)
    multi = base_mask.sum(axis=1) >= 2.0
    if not np.any(multi):
        return p_full, p_full

    jk_sum = np.zeros_like(p_full)
    jk_cnt = np.zeros((n, 1), dtype=np.float64)
    for s_i in range(6):
        has_s = multi & (base_mask[:, s_i] > 0.5)
        if not np.any(has_s):
            continue
        idx_s = np.where(has_s)[0]
        m_sub = base_mask[idx_s].copy()
        m_sub[:, s_i] = 0.0
        jk_sum[idx_s] += _run(idx_s, m_sub)
        jk_cnt[idx_s] += 1.0
    jk_avg = np.where(jk_cnt > 0, jk_sum / np.maximum(jk_cnt, 1.0), p_full)
    p_tta = row_zscore_np(np.where(jk_cnt > 0, 0.67 * p_full + 0.33 * jk_avg, p_full))
    return p_full, p_tta


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"=== Step 43: RetrievalICL v2 (25-Token ICL + sqrt(500) u_lm + Learned Source Gate) | device={device} ===", flush=True)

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
    sg2i = {g: i for i, g in enumerate(scored_genes)}
    n_sc = len(scored_genes)

    meta_df = train_df[list(META_COLS)].reset_index(drop=True)
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32)
    del train_df

    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(np.maximum(base_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), 0.0)), nan=0.0)
        for ln in ALL_LINES
    }
    b_mat_all = np.vstack([baseline_log[ln] for ln in ALL_LINES]).T  # [6546, 6]
    b_mat_c = b_mat_all - b_mat_all.mean(axis=1, keepdims=True)
    b_mat_norm = (b_mat_c / np.maximum(np.linalg.norm(b_mat_c, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    u_lm_6546, u_lm_500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u_lm_6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx]
        v5c = v5 - float(v5.mean())
        u_lm_500[ln] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)

    # Full-train bank & source lookups (strictly for test inference ONLY — zero CV leakage!)
    x_imp_full = x_all.astype(np.float64).copy()
    line_rms_full: dict[str, float] = {}
    for ln in ALL_LINES:
        rows = np.where(meta_df["line"].to_numpy() == ln)[0]
        sub = x_imp_full[rows]
        cm = np.where(np.sum(~np.isnan(sub), axis=0) > 0, np.nansum(sub, axis=0) / np.maximum(np.sum(~np.isnan(sub), axis=0), 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            sub[nan_m] = np.take(cm, np.where(nan_m)[1])
            x_imp_full[rows] = sub
        line_rms_full[ln] = max(float(np.sqrt(np.mean(sub * sub))), 1e-6)

    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for idx_r, (ln, g, nc) in enumerate(zip(meta_df["line"], meta_df["target_gene"], meta_df["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

    def _make_yz500(x_raw_mat: np.ndarray, mdf: pd.DataFrame) -> np.ndarray:
        y5 = x_raw_mat[:, scored_col_idx].astype(np.float64)
        ym = ~np.isnan(y5)
        for ii, gg in enumerate(mdf["target_gene"]):
            si = sg2i.get(str(gg))
            if si is not None:
                ym[ii, si] = False
        yz = np.zeros_like(y5, dtype=np.float32)
        for ii in range(len(y5)):
            m = ym[ii]
            if m.sum() >= 2:
                v = y5[ii, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    yz[ii, m] = (vc / sd).astype(np.float32)
        return yz

    def _make_unit_orth(x_imp_mat: np.ndarray, lns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xu = x_imp_mat / np.maximum(np.linalg.norm(x_imp_mat, axis=1, keepdims=True), 1e-8)
        xo = x_imp_mat.copy()
        for ln in ALL_LINES:
            m = lns == ln
            if not np.any(m):
                continue
            sub = xo[m] - xo[m].mean(axis=1, keepdims=True)
            u = u_lm_6546[ln]
            sub = sub - (sub @ u)[:, None] * u[None, :]
            xo[m] = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8)
        return xu.astype(np.float32), xo.astype(np.float32)

    yz500_full = _make_yz500(x_all, meta_df)
    ln_full_arr = meta_df["line"].astype(str).to_numpy()
    tg_full_arr = meta_df["target_gene"].astype(str).to_numpy()
    w_full_arr = (meta_df["n_cells"].to_numpy(dtype=np.float64) / (meta_df["n_cells"].to_numpy(dtype=np.float64) + 30.0)).astype(np.float32)
    xu_full, xo_full = _make_unit_orth(x_imp_full, ln_full_arr)

    folds = make_cross_line_folds(meta_df, n_splits=10, seed=42)
    n_splits, n_seeds, n_epochs, swa_start, batch_size, k_nb = 10, 5, 95, 68, 256, 24

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step43_icl_v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f_env = os.environ.get("ICL2_FOLDS", "").strip()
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

        # Fold-strict imputation & lookups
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

        by_gene_tr: dict[str, dict[str, tuple[int, float]]] = {}
        for idx_r, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene_tr.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

        has_src_tr = np.array(
            [any(s != str(ln) for s in by_gene_tr.get(str(g), {})) for ln, g in zip(meta_tr["line"], meta_tr["target_gene"])],
            dtype=bool,
        )
        use_pos = np.where(has_src_tr)[0]
        meta_use = meta_tr.iloc[use_pos].reset_index(drop=True)

        tg_emb, b_mat, vt_tok, vt_lat, vt_aux = fit_fold_bases(
            x_imp_tr, line_rows_tr, baseline_log, scored_col_idx, seed=42 + fold_id
        )
        x_mean_tr = np.mean(
            np.vstack([x_imp_tr[line_rows_tr[ln]] / line_rms_tr[ln] for ln in ALL_LINES if line_rows_tr[ln]]),
            axis=0,
            keepdims=True,
        )

        # Exact-LOO Pairwise Ridge for ALL train rows (bank), use rows, val rows, and test rows (by_gene_full!)
        ridge_tr_all, ridge_use, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_tr, meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )
        pack_tr_all = build_query_pack(
            meta_tr, by_gene_tr, x_imp_tr, line_rms_tr, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_use = {k: v[use_pos] for k, v in pack_tr_all.items()}
        pack_va = build_query_pack(
            meta_va, by_gene_tr, x_imp_tr, line_rms_tr, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        pack_te = build_query_pack(
            test_df, by_gene_full, x_imp_full, line_rms_full, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )

        # Pooled Ridge for bank & queries (needed for ICL neighbor residual z_y - z_ridge!)
        rp_tr_all = pool_ridge_np(ridge_tr_all, pack_tr_all["src_w"], pack_tr_all["src_mask"])
        rp_use = rp_tr_all[use_pos]
        rp_va = pool_ridge_np(ridge_va, pack_va["src_w"], pack_va["src_mask"])
        rp_te = pool_ridge_np(ridge_te, pack_te["src_w"], pack_te["src_mask"])

        # Also build full-train bank pooled Ridge for test-time retrieval (strictly using fold's pair_wb!)
        pack_full_for_te = build_query_pack(
            meta_df, by_gene_full, x_imp_full, line_rms_full, x_mean_tr, vt_tok,
            scored_col_idx, baseline_log, b_mat, u_lm_6546, u_lm_500, tg_emb, g2c,
        )
        # Re-use fold's Ridge predictions on full train (strictly fold's Ridge weights, full-train lookups)
        rp_full_bank = np.zeros((len(meta_df), n_sc), dtype=np.float32)
        rp_full_bank[tr_idx] = rp_tr_all
        rp_full_bank[va_idx] = rp_va
        has_r_tr_all = (pack_tr_all["src_mask"].sum(axis=1) > 0.5).astype(np.float32)
        has_r_full = (pack_full_for_te["src_mask"].sum(axis=1) > 0.5).astype(np.float32)

        yz500_tr = _make_yz500(x_tr, meta_tr)
        ln_tr_arr = meta_tr["line"].astype(str).to_numpy()
        tg_tr_arr = meta_tr["target_gene"].astype(str).to_numpy()
        w_tr_bank = (meta_tr["n_cells"].to_numpy(dtype=np.float64) / (meta_tr["n_cells"].to_numpy(dtype=np.float64) + 30.0)).astype(np.float32)
        xu_tr, xo_tr = _make_unit_orth(x_imp_tr, ln_tr_arr)

        # Build Top-24 ICL retrieval packs (strictly leak-free!)
        nb_idx_use, nb_mask_use, nb_edge_use = build_icl_retrieval_pack(
            meta_use, rp_use, meta_tr, yz500_tr, rp_tr_all, has_r_tr_all,
            xu_tr, xo_tr, ln_tr_arr, tg_tr_arr, w_tr_bank,
            xu_tr, xo_tr, ln_tr_arr, tg_tr_arr, w_tr_bank,
            b_mat_norm, g2c, k_nb=k_nb,
        )
        nb_idx_va, nb_mask_va, nb_edge_va = build_icl_retrieval_pack(
            meta_va, rp_va, meta_tr, yz500_tr, rp_tr_all, has_r_tr_all,
            xu_tr, xo_tr, ln_tr_arr, tg_tr_arr, w_tr_bank,
            xu_tr, xo_tr, ln_tr_arr, tg_tr_arr, w_tr_bank,
            b_mat_norm, g2c, k_nb=k_nb,
        )
        nb_idx_te, nb_mask_te, nb_edge_te = build_icl_retrieval_pack(
            test_df, rp_te, meta_df, yz500_full, rp_full_bank, has_r_full,
            xu_full, xo_full, ln_full_arr, tg_full_arr, w_full_arr,
            xu_full, xo_full, ln_full_arr, tg_full_arr, w_full_arr,
            b_mat_norm, g2c, k_nb=k_nb,
        )

        # Targets + aux targets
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

        x_use_norm = np.vstack([x_imp_tr[r] / line_rms_tr[str(meta_tr.loc[r, "line"])] for r in use_pos])
        y_aux_tr = ((x_use_norm - x_mean_tr) @ vt_aux.T).astype(np.float32)
        y_aux_tr = (y_aux_tr - y_aux_tr.mean(axis=0, keepdims=True)) / np.maximum(y_aux_tr.std(axis=0, keepdims=True), 1e-6)

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)
        n_use = len(meta_use)

        # Standardize src_tok strictly inside fold
        tk_std = np.maximum(pack_use["src_tok"][:, :, :96].std(axis=(0, 1), keepdims=True), 1e-6)
        for pk in (pack_use, pack_va, pack_te):
            pk["src_tok"] = pk["src_tok"].copy()
            pk["src_tok"][:, :, :96] = pk["src_tok"][:, :, :96] / tk_std

        t_src_tok = torch.from_numpy(pack_use["src_tok"]).to(device)
        t_src_raw = torch.from_numpy(pack_use["src_raw500"]).to(device)
        t_src_mask = torch.from_numpy(pack_use["src_mask"]).to(device)
        t_src_w = torch.from_numpy(pack_use["src_w"]).to(device)
        t_src_ridge = torch.from_numpy(ridge_use).to(device)
        t_tg_feat = torch.from_numpy(pack_use["tg_feat"]).to(device)
        t_base_cond = torch.from_numpy(pack_use["base_cond"]).to(device)
        t_u_lm = torch.from_numpy(pack_use["u_lm"]).to(device)
        t_nb_idx = torch.from_numpy(nb_idx_use).to(device)
        t_nb_mask = torch.from_numpy(nb_mask_use).to(device)
        t_nb_edge = torch.from_numpy(nb_edge_use).to(device)
        t_bank_yz_tr = torch.from_numpy(yz500_tr).to(device)
        t_bank_r_tr = torch.from_numpy(rp_tr_all).to(device)
        t_bank_yz_full = torch.from_numpy(yz500_full).to(device)
        t_bank_r_full = torch.from_numpy(rp_full_bank).to(device)
        t_y_zero = torch.from_numpy(y_tr_zero).to(device)
        t_y_norm = torch.from_numpy(y_tr_norm).to(device)
        t_y_aux = torch.from_numpy(y_aux_tr).to(device)
        t_y_mask = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w_tr = torch.from_numpy(w_tr).to(device)
        vt_lat_t = torch.from_numpy(vt_lat).to(device)
        # Precompute 128-d pathway latents for the retrieval banks ONCE per fold (5x faster!)
        t_bank_zy_tr = torch.matmul(t_bank_yz_tr, vt_lat_t.T)
        t_bank_zr_tr = torch.matmul(t_bank_r_tr, vt_lat_t.T)
        t_bank_zy_full = torch.matmul(t_bank_yz_full, vt_lat_t.T)
        t_bank_zr_full = torch.matmul(t_bank_r_full, vt_lat_t.T)

        va_full_seeds, va_tta_seeds, te_tta_seeds = [], [], []
        for s_i in range(n_seeds):
            seed_cur = 5000 + fold_id * 53 + s_i * 137
            torch.manual_seed(seed_cur)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_cur)
            np.random.seed(seed_cur)

            model = RetrievalICLTransformer(
                tok_dim=pack_use["src_tok"].shape[-1],
                tg_dim=pack_use["tg_feat"].shape[-1],
                cond_dim=pack_use["base_cond"].shape[-1],
                lat_dim=vt_lat.shape[0],
                n_scored=n_sc,
                aux_dim=256,
                d_model=256,
                n_heads=8,
                n_layers=4,
                dropout=0.18,
            ).to(device)
            swa_model = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.06)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.5e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    s_tok = t_src_tok[idx]
                    s_raw = t_src_raw[idx]
                    s_mask = apply_line_subset_dropout(t_src_mask[idx], p_row=0.55, p_drop=0.35)
                    s_w = t_src_w[idx]
                    s_ridge = t_src_ridge[idx]
                    tg_f = t_tg_feat[idx]
                    b_cond = t_base_cond[idx]
                    u_b = t_u_lm[idx]

                    nb_i = t_nb_idx[idx]
                    nb_m = t_nb_mask[idx]
                    nb_e = t_nb_edge[idx]
                    # Context Token Dropout (randomly drop 25% of neighbors + 15% chance drop ALL neighbors so cross-line backbone stays rock-solid!)
                    keep_nb = (torch.rand_like(nb_m) >= 0.25).to(nb_m.dtype)
                    drop_all = (torch.rand((len(idx), 1), device=device) < 0.15).to(nb_m.dtype)
                    nb_m = nb_m * keep_nb * (1.0 - drop_all)

                    # Mild source token regularization noise
                    s_tok = s_tok + 0.06 * torch.randn_like(s_tok) * s_mask.unsqueeze(-1)
                    nb_yz = t_bank_yz_tr[nb_i]
                    nb_rg = t_bank_r_tr[nb_i]
                    nb_zy = t_bank_zy_tr[nb_i]
                    nb_zr = t_bank_zr_tr[nb_i]

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        out_sc, out_aux = model(
                            s_tok, s_raw, s_mask, s_w, s_ridge, tg_f, b_cond, u_b,
                            nb_yz, nb_rg, nb_zy, nb_zr, nb_e, nb_m, vt_lat_t,
                        )
                        loss = masked_pearson_mse_loss(
                            out_sc.float(), t_y_zero[idx], t_y_norm[idx], t_y_mask[idx], t_w_tr[idx], mse_weight=0.12
                        ) + 0.15 * torch.mean((out_aux.float() - t_y_aux[idx]) ** 2)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                    scaler.step(opt)
                    scaler.update()
                sched.step()

                if ep >= swa_start:
                    with torch.no_grad():
                        if swa_n == 0:
                            for ps, p in zip(swa_model.parameters(), model.parameters()):
                                ps.copy_(p)
                        else:
                            for ps, p in zip(swa_model.parameters(), model.parameters()):
                                ps.mul_(swa_n / (swa_n + 1.0)).add_(p, alpha=1.0 / (swa_n + 1.0))
                        swa_n += 1

            pf, pt = predict_icl_jackknife(
                swa_model, pack_va, ridge_va, nb_idx_va, nb_mask_va, nb_edge_va,
                t_bank_yz_tr, t_bank_r_tr, t_bank_zy_tr, t_bank_zr_tr, vt_lat_t, device,
            )
            _, pte = predict_icl_jackknife(
                swa_model, pack_te, ridge_te, nb_idx_te, nb_mask_te, nb_edge_te,
                t_bank_yz_full, t_bank_r_full, t_bank_zy_full, t_bank_zr_full, vt_lat_t, device,
            )
            va_full_seeds.append(pf)
            va_tta_seeds.append(pt)
            te_tta_seeds.append(pte)

        va_stack = np.stack(va_tta_seeds, axis=0)
        va_ens = row_zscore_np(np.mean(va_stack, axis=0))
        va_full = row_zscore_np(np.mean(np.stack(va_full_seeds, axis=0), axis=0))
        var_va = np.mean(np.var(va_stack, axis=0), axis=1)
        te_fold = row_zscore_np(np.mean(np.stack(te_tta_seeds, axis=0), axis=0))
        te_accum += te_fold / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_f, _ = score_pearson(y_va_true, va_full, tg_va, scored_genes)
        sc_t, _ = score_pearson(y_va_true, va_ens, tg_va, scored_genes)
        sc_s0, _ = score_pearson(y_va_true, va_tta_seeds[0], tg_va, scored_genes)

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
            f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): seed0={sc_s0:.5f} | full={sc_f:.5f} | {n_seeds}-seed ICL+TTA={sc_t:.5f}",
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

    print(f"\n=== Step 39 RetrievalICLTransformer Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} ICL-Transformers + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step43_gpu_perturb_icl_v2_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=oof_all.astype(np.float32),
        pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_perturb_icl.json").write_text(
        json.dumps({"step39_perturb_icl": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat(
        [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)],
        axis=1,
    )
    sub_path = out_dir / "SUB-079_step43_gpu_perturb_icl_v2.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

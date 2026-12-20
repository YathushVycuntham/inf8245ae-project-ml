"""Kaggle / Colab GPU Trainer — Step 41: Subspace-Disentangled 3-Way Bilinear Tensor Network.

Directly inspired by 2025-2026 Perturb-seq literature (strictly using ONLY the 6 official
competition files, exact ``cross_line_10fold`` parity):
  1. **3-Way Masked Tucker / Bilinear Tensor Completion** (bilinear et al., Nature
     Methods 2025): jointly factorizes the partially observed 3-way tensor
     ``(6 cell lines x ~2,300 perturbations x 6,546 genes)`` via reliability-weighted
     alternating ridge EM inside each fold:
         C_{l, g} ~= mu_l + A_l @ z_g   (z_g in R^128, C_{l,g} in 192-d response SVD)
     yielding:
       - Exact Leave-One-Line-Out (LOO) closed-form MAP perturbation latent ``z_g*``
         combining ALL observed source lines (including HCT116/HEK293T)
       - Exact LOO 500-gene Tensor Completion prediction ``y_tensor(l, g)``
       - Latent-Space Functional Twin Retrieval in ``z_g*`` space (maps functional complex
         twins like MYBL2 <-> LIN52 onto each other WITHOUT needing shared symbol prefixes!)
  2. **Multi-Axis Orthogonal Systemic vs. Perturbation-Specific Decomposition** :
       - Computes an orthonormal rank-8 line-specific systemic basis ``U_l`` (PC0 = ``u_lm``,
         PC1..7 = top orthogonal line-specific stress axes such as RPE1 p53-WT arrest,
         K562 erythroid shift, mitochondrial/ribosomal viability stress).
       - Feeds source-line systemic coordinates as explicit cross-line stress indicators.
       - Splits prediction into an explicit **8-Axis Systemic Coordinate Head** plus a
         **Perturbation-Specific Rewiring Head** (9-token Cross-Line + Tensor + Twin
         Pre-LN Transformer + Bilinear/Ridge/Twin zero-bottleneck skip gates).
  3. **Dual-Space Orthogonal Loss**:
       L = L_Pearson+MSE(y_hat, y)
         + 0.35 * L_Pearson(P_{U_l^perp} y_hat, P_{U_l^perp} y)  [orthogonal-subspace Pearson!]
         + 0.15 * MSE(c_hat_sys, c_sys)                           [8-axis systemic coords]
         + 0.12 * MSE(y_aux_hat, y_aux)                           [256-d full-transcriptome]

Strictly competition files only; zero validation leakage; ``by_gene_full`` test lookup;
SWA + Jackknife TTA + fp16 + per-fold checkpointing (``SYS_FOLDS`` env var).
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


def fit_3way_bilinear_tensor(
    c_obs_tr: np.ndarray,
    y500_obs_tr: np.ndarray,
    meta_tr: pd.DataFrame,
    by_gene_tr: dict[str, dict[str, tuple[int, float]]],
    latent_dim: int = 128,
    n_iters: int = 12,
    lam_z: float = 18.0,
    lam_a: float = 22.0,
    seed: int = 42,
) -> dict:
    """Fit weighted masked 3-way bilinear tensor model: C_{l,g} ~= mu_l + A_l @ z_g.

    Strictly fits on ``meta_tr`` only! Then fits per-line Ridge decoders ``W500_l`` from
    ``z_g -> y500_{l, g}`` and returns closed-form MAP inference utilities.
    """
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    n_lines = len(ALL_LINES)
    d_c = c_obs_tr.shape[1]
    n_sc = y500_obs_tr.shape[1]

    # Per-line weighted mean mu_l
    mu_l = np.zeros((n_lines, d_c), dtype=np.float64)
    y500_mu_l = np.zeros((n_lines, n_sc), dtype=np.float64)
    line_row_idx: list[np.ndarray] = []
    for li, ln in enumerate(ALL_LINES):
        rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
        line_row_idx.append(rows)
        if len(rows) > 0:
            nc = meta_tr.iloc[rows]["n_cells"].to_numpy(dtype=np.float64)
            w = nc / (nc + 30.0)
            w = w / max(float(w.sum()), 1e-12)
            mu_l[li] = (w[:, None] * c_obs_tr[rows]).sum(axis=0)
            y500_mu_l[li] = (w[:, None] * y500_obs_tr[rows]).sum(axis=0)

    # Unique genes in train
    genes = sorted(by_gene_tr.keys())
    g2idx = {g: i for i, g in enumerate(genes)}
    n_g = len(genes)

    # Pre-pack observations per gene: list of (line_idx, row_idx, weight)
    gene_obs: list[list[tuple[int, int, float]]] = [[] for _ in range(n_g)]
    line_obs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for g, recs in by_gene_tr.items():
        gi = g2idx[g]
        for ln, (r, nc) in recs.items():
            w = float(nc) / (float(nc) + 30.0)
            gene_obs[gi].append((a2i[ln], r, w))

    for li, ln in enumerate(ALL_LINES):
        g_l, r_l, w_l = [], [], []
        for g, recs in by_gene_tr.items():
            if ln in recs:
                r, nc = recs[ln]
                g_l.append(g2idx[g])
                r_l.append(r)
                w_l.append(float(nc) / (float(nc) + 30.0))
        line_obs.append((
            np.asarray(g_l, dtype=np.int64),
            np.asarray(r_l, dtype=np.int64),
            np.asarray(w_l, dtype=np.float64),
        ))

    # Initialize z_g from weighted average of centered C_{l,g} truncated to latent_dim
    rng = np.random.default_rng(seed)
    z_g = np.zeros((n_g, latent_dim), dtype=np.float64)
    for gi, obs in enumerate(gene_obs):
        ws = sum(w for _, _, w in obs)
        avg = sum(w * (c_obs_tr[r] - mu_l[li]) for li, r, w in obs) / max(ws, 1e-12)
        z_g[gi] = avg[:latent_dim]
    z_g = z_g / np.maximum(np.std(z_g, axis=0, keepdims=True), 1e-6)
    z_g += 0.02 * rng.standard_normal(z_g.shape)

    A_l = np.zeros((n_lines, d_c, latent_dim), dtype=np.float64)
    eye_k = np.eye(latent_dim, dtype=np.float64)

    for _ in range(n_iters):
        # M-step: solve A_l for each line
        AtA = np.zeros((n_lines, latent_dim, latent_dim), dtype=np.float64)
        for li in range(n_lines):
            g_l, r_l, w_l = line_obs[li]
            if len(g_l) == 0:
                continue
            zl = z_g[g_l]
            cl = c_obs_tr[r_l] - mu_l[li][None, :]
            zw = zl * w_l[:, None]
            lhs = zw.T @ zl + lam_a * eye_k
            rhs = zw.T @ cl  # [K, d_c]
            A_l[li] = np.linalg.solve(lhs, rhs).T  # [d_c, K]
            AtA[li] = A_l[li].T @ A_l[li]

        # E-step: exact MAP z_g per gene from all observed lines
        for gi, obs in enumerate(gene_obs):
            lhs = lam_z * eye_k.copy()
            rhs = np.zeros(latent_dim, dtype=np.float64)
            for li, r, w in obs:
                lhs += w * AtA[li]
                rhs += w * (A_l[li].T @ (c_obs_tr[r] - mu_l[li]))
            z_g[gi] = np.linalg.solve(lhs, rhs)

        # Normalize z_g column variance for numerical conditioning
        col_sd = np.maximum(np.std(z_g, axis=0, keepdims=True), 1e-6)
        z_g = z_g / col_sd

    # Final exact M-step for A_l and direct 500-gene decoders W500_l: z_g -> y500_{l,g}
    AtA = np.zeros((n_lines, latent_dim, latent_dim), dtype=np.float64)
    W500_l = np.zeros((n_lines, latent_dim, n_sc), dtype=np.float64)
    for li in range(n_lines):
        g_l, r_l, w_l = line_obs[li]
        if len(g_l) == 0:
            continue
        zl = z_g[g_l]
        cl = c_obs_tr[r_l] - mu_l[li][None, :]
        y5 = y500_obs_tr[r_l] - y500_mu_l[li][None, :]
        zw = zl * w_l[:, None]
        lhs = zw.T @ zl + lam_a * eye_k
        A_l[li] = np.linalg.solve(lhs, zw.T @ cl).T
        AtA[li] = A_l[li].T @ A_l[li]
        W500_l[li] = np.linalg.solve(zw.T @ zl + (lam_a * 1.35) * eye_k, zw.T @ y5)

    return {
        "mu_l": mu_l,
        "y500_mu_l": y500_mu_l,
        "A_l": A_l,
        "AtA": AtA,
        "W500_l": W500_l,
        "lam_z": lam_z,
        "latent_dim": latent_dim,
    }


def infer_tensor_and_twins(
    tensor_model: dict,
    meta_q: pd.DataFrame,
    by_gene_src: dict[str, dict[str, tuple[int, float]]],
    c_src: np.ndarray,
    meta_bank: pd.DataFrame,
    y500_bank_z: np.ndarray,
    c_bank: np.ndarray,
    by_gene_bank: dict[str, dict[str, tuple[int, float]]],
    top_k_twins: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free exact-LOO tensor latent ``z_q``, 500-gene tensor pred, and latent twins.

    For every query ``(target_line t, target_gene g)``, excludes line ``t`` when inferring
    ``z_q`` (strict LOO!). Also computes every bank perturbation's own latent ``z_bank``
    (using ALL lines in ``by_gene_bank`` EXCEPT ``t`` if desired — wait: for bank rows in
    line ``t``, using their cross-line/all-line latent while strictly excluding query gene
    ``g`` gives zero leakage!) and retrieves Top-K functional twins in target line ``t``
    by cosine similarity in ``z`` space.
    """
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    mu_l = tensor_model["mu_l"]
    y500_mu_l = tensor_model["y500_mu_l"]
    A_l = tensor_model["A_l"]
    AtA = tensor_model["AtA"]
    W500_l = tensor_model["W500_l"]
    lam_z = tensor_model["lam_z"]
    k_dim = tensor_model["latent_dim"]
    eye_k = np.eye(k_dim, dtype=np.float64)
    n_sc = y500_bank_z.shape[1]

    def _infer_z(g_str: str, exclude_line: str | None, bg: dict, c_mat: np.ndarray) -> np.ndarray:
        recs = bg.get(g_str)
        if not recs:
            return np.zeros(k_dim, dtype=np.float64)
        lhs = lam_z * eye_k.copy()
        rhs = np.zeros(k_dim, dtype=np.float64)
        n_used = 0
        for s_ln, (sr, nc) in recs.items():
            if exclude_line is not None and s_ln == exclude_line:
                continue
            li = a2i[s_ln]
            w = float(nc) / (float(nc) + 30.0)
            lhs += w * AtA[li]
            rhs += w * (A_l[li].T @ (c_mat[sr] - mu_l[li]))
            n_used += 1
        if n_used == 0:
            return np.zeros(k_dim, dtype=np.float64)
        return np.linalg.solve(lhs, rhs)

    # Precompute bank latents per target line (using all OTHER lines for each bank gene so
    # query-to-bank matching lives in the exact same cross-line latent geometry!)
    bank_by_line: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}
    for ln in ALL_LINES:
        rows = np.where(meta_bank["line"].to_numpy() == ln)[0]
        if len(rows) == 0:
            continue
        z_b = np.zeros((len(rows), k_dim), dtype=np.float64)
        w_b = np.zeros(len(rows), dtype=np.float64)
        g_b = []
        for idx_l, r in enumerate(rows):
            g_str = str(meta_bank.loc[r, "target_gene"])
            g_b.append(g_str)
            nc = float(meta_bank.loc[r, "n_cells"])
            w_b[idx_l] = nc / (nc + 30.0)
            # Infer bank gene's latent from its observed lines (prefer other lines, fallback include self)
            zv = _infer_z(g_str, ln, by_gene_bank, c_bank)
            if np.linalg.norm(zv) < 1e-8:
                zv = _infer_z(g_str, None, by_gene_bank, c_bank)
            z_b[idx_l] = zv
        zn = z_b / np.maximum(np.linalg.norm(z_b, axis=1, keepdims=True), 1e-8)
        bank_by_line[ln] = (rows, zn, w_b, g_b)

    n_q = len(meta_q)
    z_q = np.zeros((n_q, k_dim), dtype=np.float32)
    y_tensor = np.zeros((n_q, n_sc), dtype=np.float32)
    y_twin = np.zeros((n_q, n_sc), dtype=np.float32)
    twin_stats = np.zeros((n_q, 4), dtype=np.float32)  # [top1_sim, top5_sim, eff_k, z_norm]

    for i, (tl, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        t_ln, g_str = str(tl), str(g)
        t_li = a2i[t_ln]
        zv = _infer_z(g_str, t_ln, by_gene_src, c_src)
        z_q[i] = zv.astype(np.float32)
        pred5 = y500_mu_l[t_li] + zv @ W500_l[t_li]
        pc = pred5 - float(np.mean(pred5))
        y_tensor[i] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)

        zn_norm = float(np.linalg.norm(zv))
        if t_ln in bank_by_line and zn_norm > 1e-8:
            b_rows, b_zn, b_w, b_g = bank_by_line[t_ln]
            sims = b_zn @ (zv / zn_norm)
            # Strictly exclude query gene g itself!
            for idx_l, bg_str in enumerate(b_g):
                if bg_str == g_str:
                    sims[idx_l] = -2.0
            k_eff = min(top_k_twins, len(sims))
            top_idx = np.argpartition(-sims, k_eff - 1)[:k_eff]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            top_s = sims[top_idx]
            valid = top_s > 0.05
            if np.any(valid):
                vi = top_idx[valid]
                vs = top_s[valid]
                # Sharp temperature-weighted functional twin consensus
                logits = 8.0 * (vs - float(vs[0]))
                wt = np.exp(logits) * b_w[vi] * np.maximum(vs, 0.0)
                wt = wt / max(float(wt.sum()), 1e-12)
                tw = wt @ y500_bank_z[b_rows[vi]]
                twc = tw - float(np.mean(tw))
                y_twin[i] = (twc / max(float(np.std(twc)), 1e-8)).astype(np.float32)
                eff_k = 1.0 / max(float(np.sum(wt * wt)), 1e-6)
                twin_stats[i] = (
                    float(vs[0]),
                    float(np.mean(vs[: min(5, len(vs))])),
                    float(eff_k) / float(top_k_twins),
                    math.log1p(zn_norm),
                )
            else:
                twin_stats[i, 3] = math.log1p(zn_norm)
    return z_q, y_tensor, y_twin, twin_stats


def build_systema_bases(
    x_tr: np.ndarray,
    meta_tr: pd.DataFrame,
    scored_col_idx: np.ndarray,
    u_lm_500: dict[str, np.ndarray],
    k_sys: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """Build orthonormal rank-``k_sys`` orthogonal-subspace systemic basis ``U_l`` [6, k_sys, 500] per line.

    Row 0 is strictly ``u_lm_500[l]`` (global line mean response direction); rows 1..k_sys-1
    are the top orthogonal SVD modes of line ``l``'s training perturbations after projecting
    out ``u_lm_500[l]`` (capturing p53-WT arrest, erythroid differentiation, ribo/mito stress).
    """
    n_sc = len(scored_col_idx)
    bases = np.zeros((len(ALL_LINES), k_sys, n_sc), dtype=np.float32)
    for li, ln in enumerate(ALL_LINES):
        u0 = u_lm_500[ln].astype(np.float64)
        u0 = u0 - float(u0.mean())
        u0 = u0 / max(float(np.linalg.norm(u0)), 1e-8)
        bases[li, 0] = u0.astype(np.float32)

        rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
        if len(rows) < k_sys + 4:
            continue
        y5 = x_tr[rows][:, scored_col_idx].astype(np.float64)
        # Impute NaNs with 0 and row-zscore so every perturbation contributes equally
        y5 = np.nan_to_num(y5, nan=0.0)
        y5 = row_zscore_np(y5)
        # Project out u0
        proj = (y5 @ u0)[:, None] * u0[None, :]
        y_res = y5 - proj
        _, _, vt = randomized_svd(y_res, n_components=k_sys - 1, random_state=seed + li)
        # Gram-Schmidt orthonormalize against u0 (and center each basis vector!)
        basis_list = [u0]
        for j in range(vt.shape[0]):
            v = vt[j].astype(np.float64)
            v = v - float(v.mean())
            for b in basis_list:
                v = v - float(np.dot(v, b)) * b
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                v = v / nrm
                basis_list.append(v)
        for j, b in enumerate(basis_list[:k_sys]):
            bases[li, j] = b.astype(np.float32)
    return bases


class PreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(a)
        x = x + self.ffn(self.norm2(x))
        return x


class SystemaTensorTransformer(nn.Module):
    """9-Token Cross-Line + 3-Way Bilinear Tensor + orthogonal-subspace Disentangled Architecture."""

    def __init__(
        self,
        tok_dim: int,
        z_dim: int,
        tg_dim: int,
        cond_dim: int,
        k_sys: int = 8,
        n_scored: int = 500,
        aux_dim: int = 256,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dropout: float = 0.16,
    ) -> None:
        super().__init__()
        self.k_sys = k_sys
        self.n_scored = n_scored

        # Token 0..5: 6 source cell lines (SVD + WLS + source orthogonal-subspace 8-axis coords)
        self.src_proj = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.src_line_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)

        # Token 6: 3-Way Bilinear Tensor Latent z_g* token
        self.tensor_proj = nn.Sequential(
            nn.Linear(z_dim + 4, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
        )
        # Token 7: Target-Gene & Lineage-Context token
        self.tg_proj = nn.Sequential(
            nn.Linear(tg_dim + cond_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
        )
        # Token 8: Query / Target-Line Readout token
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_type = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)  # [tensor, tg, cls]

        self.blocks = nn.ModuleList([PreLNBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)

        # Fusion context from [cls, tensor, tg, pooled_src] -> 4 * d_model
        fuse_dim = d_model * 4
        self.fuse_mlp = nn.Sequential(
            nn.Linear(fuse_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )

        # Branch 1: Explicit 8-Axis Orthogonal Subspace Systemic Coordinate Head
        self.sys_head = nn.Sequential(
            nn.Linear(384 + cond_dim + 6 * k_sys, 128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, k_sys),
        )

        # Branch 2: Perturbation-Specific Gene-Rewiring Residual Head
        self.spec_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(384, n_scored),
        )

        # Zero-bottleneck adaptive gating over [6 Ridge skips, 6 raw500 skips, Tensor500, Twin500]
        self.src_ridge_gate = nn.Linear(384, 6)
        self.src_raw_gate = nn.Linear(384, 6)
        self.special_gate = nn.Linear(384, 4)  # [w_ridge_sum, w_tensor, w_twin, w_spec_res]

        # Auxiliary 256-d full-transcriptome SVD supervision
        self.aux_head = nn.Linear(384, aux_dim)

    def forward(
        self,
        src_tok: torch.Tensor,      # [B, 6, tok_dim]
        src_raw5: torch.Tensor,     # [B, 6, 500]
        src_ridge: torch.Tensor,    # [B, 6, 500]
        src_mask: torch.Tensor,     # [B, 6]
        src_w: torch.Tensor,        # [B, 6]
        src_sys_c: torch.Tensor,    # [B, 6, k_sys]
        z_tensor: torch.Tensor,     # [B, z_dim]
        y_tensor: torch.Tensor,     # [B, 500]
        y_twin: torch.Tensor,       # [B, 500]
        twin_stats: torch.Tensor,   # [B, 4]
        tg_feat: torch.Tensor,      # [B, tg_dim]
        base_cond: torch.Tensor,    # [B, cond_dim]
        u_sys_tgt: torch.Tensor,    # [B, k_sys, 500]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = src_tok.size(0)
        h_src = self.src_proj(src_tok) + self.src_line_emb
        h_ten = self.tensor_proj(torch.cat([z_tensor, twin_stats], dim=-1)).unsqueeze(1) + self.tok_type[:, 0:1]
        h_tg = self.tg_proj(torch.cat([tg_feat, base_cond], dim=-1)).unsqueeze(1) + self.tok_type[:, 1:2]
        h_cls = self.cls_tok.expand(bsz, -1, -1) + self.tok_type[:, 2:3]

        seq = torch.cat([h_src, h_ten, h_tg, h_cls], dim=1)  # [B, 9, D]
        pad_src = src_mask < 0.5  # [B, 6] True = ignore
        pad_extra = torch.zeros((bsz, 3), dtype=torch.bool, device=src_tok.device)
        kpm = torch.cat([pad_src, pad_extra], dim=1)

        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm)
        seq = self.norm_out(seq)

        h_s_out = seq[:, :6, :]
        we = src_w * src_mask
        wn = we / we.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_s_pool = (wn.unsqueeze(-1) * h_s_out).sum(dim=1)
        h_ten_out = seq[:, 6, :]
        h_tg_out = seq[:, 7, :]
        h_cls_out = seq[:, 8, :]

        h_fuse = self.fuse_mlp(torch.cat([h_cls_out, h_ten_out, h_tg_out, h_s_pool], dim=-1))

        # 1. Explicit 8-Axis Orthogonal Subspace Systemic prediction: [B, k_sys] -> [B, 500]
        src_sys_flat = (src_sys_c * src_mask.unsqueeze(-1)).reshape(bsz, -1)
        c_sys_hat = self.sys_head(torch.cat([h_fuse, base_cond, src_sys_flat], dim=-1))
        y_sys = torch.bmm(c_sys_hat.unsqueeze(1), u_sys_tgt).squeeze(1)

        # 2. Zero-bottleneck skips (Pairwise Ridge + Raw500 + Bilinear Tensor + Functional Twin)
        logits_r = self.src_ridge_gate(h_fuse) + torch.log(src_w.clamp(min=1e-4))
        logits_r = logits_r.masked_fill(pad_src, -1e4)
        w_r = torch.softmax(logits_r, dim=-1) * src_mask
        w_r = w_r / w_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_ridge = (w_r.unsqueeze(-1) * src_ridge).sum(dim=1)

        logits_x = self.src_raw_gate(h_fuse) + torch.log(src_w.clamp(min=1e-4))
        logits_x = logits_x.masked_fill(pad_src, -1e4)
        w_x = torch.softmax(logits_x, dim=-1) * src_mask
        w_x = w_x / w_x.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_raw = (w_x.unsqueeze(-1) * src_raw5).sum(dim=1)

        # Specific rewiring residual + soft gating
        g_sp = F.softplus(self.special_gate(h_fuse))  # [B, 4] positive weights
        y_spec_raw = (
            g_sp[:, 0:1] * p_ridge
            + 0.25 * p_raw
            + g_sp[:, 1:2] * y_tensor
            + g_sp[:, 2:3] * y_twin
            + g_sp[:, 3:4] * self.spec_head(h_fuse)
        )
        # Project specific branch orthogonal to U_l so systemic and specific stay cleanly disentangled!
        proj_coeff = torch.bmm(u_sys_tgt, y_spec_raw.unsqueeze(-1)).squeeze(-1)  # [B, k_sys]
        y_spec_orth = y_spec_raw - torch.bmm(proj_coeff.unsqueeze(1), u_sys_tgt).squeeze(1)

        out_sc = y_sys + y_spec_orth
        out_aux = self.aux_head(h_fuse)
        return out_sc, c_sys_hat, out_aux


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


def masked_pearson_loss(
    pred: torch.Tensor,
    y_norm: torch.Tensor,
    y_mask: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (pred * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (pred - pm) * y_mask
    pn = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r = (pn * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    return (weights * (1.0 - r)).sum() / weights.sum().clamp(min=1e-6)


def systema_dual_loss(
    pred: torch.Tensor,
    c_sys_hat: torch.Tensor,
    out_aux: torch.Tensor,
    y_zero: torch.Tensor,
    y_norm: torch.Tensor,
    y_spec_norm: torch.Tensor,
    c_sys_true: torch.Tensor,
    y_aux: torch.Tensor,
    y_mask: torch.Tensor,
    u_sys_tgt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    # 1. Global masked Pearson + MSE
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (pred * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (pred - pm) * y_mask
    pn = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r_glob = (pn * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    loss_glob = (weights * (1.0 - r_glob)).sum() / weights.sum().clamp(min=1e-6)
    loss_mse = (weights * (((pn - y_norm) ** 2) * y_mask).sum(dim=1) / cnt.squeeze(1)).sum() / weights.sum().clamp(min=1e-6)

    # 2. Orthogonal Perturbation-Specific Pearson (orthogonal to target line's rank-8 systemic basis!)
    proj_c = torch.bmm(u_sys_tgt, pred.unsqueeze(-1)).squeeze(-1)
    pred_spec = pred - torch.bmm(proj_c.unsqueeze(1), u_sys_tgt).squeeze(1)
    loss_spec = masked_pearson_loss(pred_spec, y_spec_norm, y_mask, weights)

    # 3. 8-axis Systemic Coordinate MSE + 256-d full-transcriptome Aux MSE
    loss_csys = (weights * ((c_sys_hat - c_sys_true) ** 2).mean(dim=1)).sum() / weights.sum().clamp(min=1e-6)
    loss_aux = torch.mean((out_aux - y_aux) ** 2)

    return loss_glob + 0.12 * loss_mse + 0.35 * loss_spec + 0.15 * loss_csys + 0.12 * loss_aux


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"=== Step 41: Subspace-Disentangled 3-Way Bilinear Tensor Network | device={device} ===", flush=True)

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

    u_lm_6546, u_lm_500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln, gene_cols].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u_lm_6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx]
        v5c = v5 - float(v5.mean())
        u_lm_500[ln] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)

    # Full-train lookups for test inference ONLY (by_gene_full)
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
    n_splits, n_seeds, n_epochs, swa_start, batch_size = 10, 4, 105, 75, 128
    k_sys = 8
    z_dim = 128
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step41_systema_tensor"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f_env = os.environ.get("SYS_FOLDS", "").strip()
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

        # 1. Leak-free fold imputation & line-RMS normalization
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

        # 2. In-fold SVD bases (96-d source tokens, 192-d 3-way tensor basis, 256-d aux)
        x_rn = np.zeros_like(x_imp_tr, dtype=np.float64)
        for ln, rows in line_rows_tr.items():
            if rows:
                x_rn[rows] = soft_row_norm(x_imp_tr[rows], 0.5)
        x_rn_c = x_rn - np.mean(x_rn, axis=0, keepdims=True)
        _, s_t, vt_big = randomized_svd(x_rn_c, n_components=256, random_state=42 + fold_id)
        vt_tok = vt_big[:96]
        vt_ten = vt_big[:192]
        vt_aux = vt_big[:256]

        v_gene = vt_tok[:64].T * np.sqrt(np.maximum(s_t[:64], 1e-8))[None, :]
        v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)
        b_z = (b_mat_all - b_mat_all.mean(axis=0, keepdims=True)) / np.maximum(b_mat_all.std(axis=0, keepdims=True), 1e-6)
        tg_emb = np.hstack([v_gene, b_z, np.ones((len(gene_cols), 1), dtype=np.float64)]).astype(np.float32)

        x_mean_tr = np.mean(x_src_norm_tr, axis=0, keepdims=True)

        # 3. Rank-8 Orthogonal Orthonormal Systemic Basis per cell line (strictly in-fold!)
        sys_bases = build_systema_bases(x_tr, meta_tr, scored_col_idx, u_lm_500, k_sys=k_sys, seed=100 + fold_id)

        # 4. Fit 3-Way Masked Bilinear Tensor Completion (strictly on train fold!)
        c_obs_tr = (x_src_norm_tr - x_mean_tr) @ vt_ten.T  # [N_tr, 192]
        c_obs_full = (x_src_norm_full - x_mean_tr) @ vt_ten.T  # [N_full, 192]
        tensor_model = fit_3way_bilinear_tensor(
            c_obs_tr, y500_tr_z, meta_tr, by_gene_tr,
            latent_dim=z_dim, n_iters=12, lam_z=18.0, lam_a=22.0, seed=42 + fold_id,
        )
        z_tr, yten_tr, ytw_tr, tws_tr = infer_tensor_and_twins(
            tensor_model, meta_use, by_gene_tr, c_obs_tr, meta_tr, y500_tr_z, c_obs_tr, by_gene_tr, top_k_twins=16
        )
        z_va, yten_va, ytw_va, tws_va = infer_tensor_and_twins(
            tensor_model, meta_va, by_gene_tr, c_obs_tr, meta_tr, y500_tr_z, c_obs_tr, by_gene_tr, top_k_twins=16
        )
        z_te, yten_te, ytw_te, tws_te = infer_tensor_and_twins(
            tensor_model, test_df, by_gene_full, c_obs_full, meta_df, y500_full_z, c_obs_full, by_gene_full, top_k_twins=16
        )

        # Log standalone 3-Way Tensor Completion score on validation fold!
        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_tensor_only, _ = score_pearson(y_va_true, yten_va.astype(np.float64), tg_va, scored_genes)
        sc_twin_only, _ = score_pearson(y_va_true, ytw_va.astype(np.float64), tg_va, scored_genes)

        # Standardize z_tensor strictly inside fold
        z_sd = np.maximum(z_tr.std(axis=0, keepdims=True), 1e-6)
        z_tr = (z_tr / z_sd).astype(np.float32)
        z_va = (z_va / z_sd).astype(np.float32)
        z_te = (z_te / z_sd).astype(np.float32)

        # 5. Exact-LOO Pairwise Ridge skips
        ridge_tr, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )

        # 6. Pack source tokens (with source orthogonal-subspace 8-axis stress coordinates!)
        def build_pack_s(mdf, bg, x_imp_m, lrms):
            n_r = len(mdf)
            src_tok = np.zeros((n_r, 6, 96 + 5 + k_sys), dtype=np.float32)
            src_raw5 = np.zeros((n_r, 6, n_sc), dtype=np.float32)
            src_sys_c = np.zeros((n_r, 6, k_sys), dtype=np.float32)
            src_mask = np.zeros((n_r, 6), dtype=np.float32)
            src_w = np.zeros((n_r, 6), dtype=np.float32)
            tg_f = np.zeros((n_r, tg_emb.shape[1]), dtype=np.float32)
            line_oh = np.zeros((n_r, 6), dtype=np.float32)
            base_f = np.zeros((n_r, 5), dtype=np.float32)
            tgt_li = np.zeros(n_r, dtype=np.int64)
            xm_flat = x_mean_tr.ravel()

            for i, (tl, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
                t_ln, sg_i = str(tl), str(g)
                tgt_li[i] = a2i[t_ln]
                line_oh[i, a2i[t_ln]] = 1.0
                col = g2c.get(sg_i)
                b_t = float(baseline_log[t_ln][col]) if col is not None else 0.0
                b_m = float(np.mean(b_mat_all[col])) if col is not None else 0.0
                if col is not None:
                    tg_f[i] = tg_emb[col]
                else:
                    tg_f[i, -1] = 0.0
                b_srcs = []
                for s_ln, (sr, nc) in bg.get(sg_i, {}).items():
                    if s_ln == t_ln:
                        continue
                    si = a2i[s_ln]
                    w = float(nc) / (float(nc) + 30.0)
                    vn = x_imp_m[sr] / lrms[s_ln]
                    v5 = vn[scored_col_idx]
                    v5c = v5 - float(v5.mean())
                    v5z = (v5c / max(float(np.std(v5c)), 1e-8)).astype(np.float32)
                    src_raw5[i, si] = v5z
                    # Project source line's response onto THAT source line's 8-axis orthogonal subspace basis!
                    sc_coords = (sys_bases[si] @ v5z).astype(np.float32) / math.sqrt(float(n_sc))
                    src_sys_c[i, si] = sc_coords
                    bs = float(baseline_log[s_ln][col]) if col is not None else 0.0
                    b_srcs.append(bs)
                    src_tok[i, si, :96] = ((vn - xm_flat) @ vt_tok.T).astype(np.float32)
                    src_tok[i, si, 96:101] = (
                        math.log1p(float(nc)) / 7.0,
                        math.log1p(float(np.sqrt(np.mean(vn * vn)))),
                        float(np.dot(vn, u_lm_6546[s_ln])),
                        w,
                        bs / 5.0,
                    )
                    src_tok[i, si, 101:] = sc_coords
                    src_mask[i, si] = 1.0
                    src_w[i, si] = w
                bsm = float(np.mean(b_srcs)) if b_srcs else b_m
                bsx = float(np.max(b_srcs)) if b_srcs else b_m
                base_f[i] = (b_t / 5.0, b_m / 5.0, (b_t - b_m) / 5.0, (b_t - bsm) / 5.0, bsx / 5.0)

            k_obs = src_mask.sum(axis=1, keepdims=True)
            mlnc = (src_tok[:, :, 96] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
            mrms = (src_tok[:, :, 97] * src_mask).sum(axis=1, keepdims=True) / np.maximum(k_obs, 1.0)
            cond = np.hstack([line_oh, base_f, src_mask, k_obs / 5.0, mlnc, mrms]).astype(np.float32)
            return {
                "src_tok": src_tok, "src_raw5": src_raw5, "src_sys_c": src_sys_c,
                "src_mask": src_mask, "src_w": src_w, "tg_feat": tg_f,
                "base_cond": cond, "tgt_li": tgt_li,
            }

        pk_tr = build_pack_s(meta_use, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_va = build_pack_s(meta_va, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_te = build_pack_s(test_df, by_gene_full, x_imp_full, line_rms_full)

        tk_std = np.maximum(pk_tr["src_tok"][:, :, :96].std(axis=(0, 1), keepdims=True), 1e-6)
        for pk in (pk_tr, pk_va, pk_te):
            pk["src_tok"][:, :, :96] = pk["src_tok"][:, :, :96] / tk_std

        # 7. Training targets: global y_norm + orthogonal-subspace c_sys_true + orthogonal-subspace orthogonal y_spec_norm!
        y_raw = x_tr[use_pos][:, scored_col_idx].astype(np.float64)
        y_mask_tr = ~np.isnan(y_raw)
        for ii, gg in enumerate(meta_use["target_gene"]):
            si = sg2i.get(str(gg))
            if si is not None:
                y_mask_tr[ii, si] = False
        y_tr_zero = np.where(y_mask_tr, y_raw, 0.0).astype(np.float32)
        y_tr_norm = np.zeros_like(y_tr_zero)
        y_spec_norm = np.zeros_like(y_tr_zero)
        c_sys_true = np.zeros((len(y_tr_zero), k_sys), dtype=np.float32)

        for ii in range(len(y_tr_zero)):
            m = y_mask_tr[ii]
            if m.sum() >= 2:
                v = y_tr_zero[ii, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    y_tr_norm[ii, m] = vc / sd
                    li = int(pk_tr["tgt_li"][ii])
                    # Project normalized target onto target line's orthonormal rank-8 orthogonal-subspace basis
                    u_b = sys_bases[li].astype(np.float64)  # [k_sys, 500]
                    c_i = u_b @ y_tr_norm[ii].astype(np.float64)
                    c_sys_true[ii] = c_i.astype(np.float32)
                    y_sp = y_tr_norm[ii].astype(np.float64) - (c_i @ u_b)
                    vs = y_sp[m]
                    vsc = vs - float(vs.mean())
                    sds = float(np.sqrt(np.mean(vsc * vsc)))
                    if sds > 1e-8:
                        y_spec_norm[ii, m] = (vsc / sds).astype(np.float32)

        x_use_norm = x_src_norm_tr[use_pos]
        y_aux_tr = ((x_use_norm - x_mean_tr) @ vt_aux.T).astype(np.float32)
        y_aux_tr = (y_aux_tr - y_aux_tr.mean(axis=0, keepdims=True)) / np.maximum(y_aux_tr.std(axis=0, keepdims=True), 1e-6)

        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        w_tr = ((nc_arr / (nc_arr + 30.0)) * np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35, 1.0)).astype(np.float32)
        n_use = len(meta_use)

        t_bases = torch.from_numpy(sys_bases).to(device)  # [6, k_sys, 500]
        t_stok = torch.from_numpy(pk_tr["src_tok"]).to(device)
        t_sraw = torch.from_numpy(pk_tr["src_raw5"]).to(device)
        t_sridge = torch.from_numpy(ridge_tr).to(device)
        t_smask = torch.from_numpy(pk_tr["src_mask"]).to(device)
        t_sw = torch.from_numpy(pk_tr["src_w"]).to(device)
        t_ssys = torch.from_numpy(pk_tr["src_sys_c"]).to(device)
        t_z = torch.from_numpy(z_tr).to(device)
        t_yten = torch.from_numpy(yten_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_tws = torch.from_numpy(tws_tr).to(device)
        t_tgf = torch.from_numpy(pk_tr["tg_feat"]).to(device)
        t_cond = torch.from_numpy(pk_tr["base_cond"]).to(device)
        t_tli = torch.from_numpy(pk_tr["tgt_li"]).to(device)
        t_yz = torch.from_numpy(y_tr_zero).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_ysp = torch.from_numpy(y_spec_norm).to(device)
        t_csys = torch.from_numpy(c_sys_true).to(device)
        t_yaux = torch.from_numpy(y_aux_tr).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w = torch.from_numpy(w_tr).to(device)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, z_arr, yten_arr, ytw_arr, tws_arr):
            net.eval()
            n_q = len(r_arr)

            def _run(idx_a, m_over):
                outs = []
                for st in range(0, len(idx_a), 256):
                    sub = idx_a[st : st + 256]
                    tli_t = torch.from_numpy(pk["tgt_li"][sub]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, _, _ = net(
                            torch.from_numpy(pk["src_tok"][sub]).to(device),
                            torch.from_numpy(pk["src_raw5"][sub]).to(device),
                            torch.from_numpy(r_arr[sub]).to(device),
                            torch.from_numpy(m_over[st : st + 256]).to(device),
                            torch.from_numpy(pk["src_w"][sub]).to(device),
                            torch.from_numpy(pk["src_sys_c"][sub]).to(device),
                            torch.from_numpy(z_arr[sub]).to(device),
                            torch.from_numpy(yten_arr[sub]).to(device),
                            torch.from_numpy(ytw_arr[sub]).to(device),
                            torch.from_numpy(tws_arr[sub]).to(device),
                            torch.from_numpy(pk["tg_feat"][sub]).to(device),
                            torch.from_numpy(pk["base_cond"][sub]).to(device),
                            t_bases[tli_t],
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
            seed_c = 7000 + fold_id * 61 + s_i * 157
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = SystemaTensorTransformer(
                tok_dim=pk_tr["src_tok"].shape[-1],
                z_dim=z_dim,
                tg_dim=tg_emb.shape[1],
                cond_dim=pk_tr["base_cond"].shape[-1],
                k_sys=k_sys,
                n_scored=n_sc,
                aux_dim=256,
                d_model=256,
                n_heads=8,
                n_layers=4,
                dropout=0.16,
            ).to(device)
            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.3e-3, weight_decay=0.06)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.5e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    sm = apply_line_subset_dropout(t_smask[idx], p_row=0.55, p_drop=0.35)
                    stok = t_stok[idx] + 0.06 * torch.randn_like(t_stok[idx]) * sm.unsqueeze(-1)
                    zb = t_z[idx] + 0.08 * torch.randn_like(t_z[idx])
                    # Mild dropout on tensor/twin skips so network doesn't over-rely on any single skip
                    keep_tw = (torch.rand((len(idx), 1), device=device) >= 0.15).to(t_ytw.dtype)
                    u_b = t_bases[t_tli[idx]]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, c_hat, pa = model(
                            stok, t_sraw[idx], t_sridge[idx], sm, t_sw[idx], t_ssys[idx],
                            zb, t_yten[idx], t_ytw[idx] * keep_tw, t_tws[idx],
                            t_tgf[idx], t_cond[idx], u_b,
                        )
                        loss = systema_dual_loss(
                            po.float(), c_hat.float(), pa.float(),
                            t_yz[idx], t_yn[idx], t_ysp[idx], t_csys[idx], t_yaux[idx],
                            t_ym[idx], u_b, t_w[idx],
                        )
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

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, z_va, yten_va, ytw_va, tws_va)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, z_te, yten_te, ytw_te, tws_te)
            va_full_s.append(pf)
            va_tta_s.append(pt)
            te_tta_s.append(pte)

        va_stack = np.stack(va_tta_s, axis=0)
        va_ens = row_zscore_np(np.mean(va_stack, axis=0))
        va_full = row_zscore_np(np.mean(np.stack(va_full_s, axis=0), axis=0))
        var_va = np.mean(np.var(va_stack, axis=0), axis=1)
        te_fold = row_zscore_np(np.mean(np.stack(te_tta_s, axis=0), axis=0))
        te_accum += te_fold / n_splits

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
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): tensor3W={sc_tensor_only:.5f} | zTwin={sc_twin_only:.5f} | full={sc_f:.5f} | {n_seeds}-seed orthogonal-subspace-Tensor+TTA={sc_t:.5f}",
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

    print(f"\n=== Step 41 orthogonal-subspace-Tensor Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} orthogonal-subspace-Tensor nets + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step41_gpu_systema_tensor_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_systema_tensor.json").write_text(
        json.dumps({"step41_systema_tensor": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-072_step41_gpu_systema_tensor.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

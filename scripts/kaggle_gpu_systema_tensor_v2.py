"""Modal / Kaggle / Colab GPU Trainer — Step 41b: orthogonal-subspace-Tensor v2 (Residual 8-Axis Systemic + Subspace-Whitened Kernel Twins).

Upgrades Step 41 with three decisive fixes:
  1. **Residual 8-Axis Orthogonal Subspace Correction (Zero-Init)** instead of hard orthogonal
     projection: preserves 100% of the calibrated exact-LOO Pairwise Ridge + 3-Way
     Bilinear Tensor + Functional Twin backbone variance, while adding an explicit
     learned 8-axis systemic residual ``U_l^T @ delta_c_sys`` (fixing RPE1 p53-WT /
     K562 erythroid sign inversions without stripping dominant variance).
  2. **Subspace-Whitened Cross-Line Functional Twin Kernel**: retrieves Top-16 target-line
     functional twins using cross-line 6,546-gene cosine similarity computed *after*
     projecting out each source line's rank-8 orthogonal-subspace systemic PCs — removing false
     viability/stress matches so unrelated lethal knockdowns don't pollute pathway twins!
  3. **Balanced Dual-Space Orthogonal Loss**: primary competition masked Pearson + MSE
     plus gentle ``0.12 * orthogonal-subspace-residualized Pearson`` (orthogonal to U_l) + 256-d aux.

Strictly uses ONLY the 6 official competition files, exact ``cross_line_10fold`` parity,
``by_gene_full`` test lookup, SWA + Jackknife TTA + fp16 + per-fold checkpointing
(``SYS2_FOLDS`` env var).
"""

from __future__ import annotations

import copy
import json
import math
import os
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


def build_systema_bases_6546_and_500(
    x_tr: np.ndarray,
    x_src_norm_tr: np.ndarray,
    meta_tr: pd.DataFrame,
    scored_col_idx: np.ndarray,
    u_lm_500: dict[str, np.ndarray],
    u_lm_6546: dict[str, np.ndarray],
    k_sys: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Build rank-8 orthonormal orthogonal-subspace bases in BOTH 500-gene scored space and 6,546-gene space."""
    n_sc = len(scored_col_idx)
    n_all = x_src_norm_tr.shape[1]
    b500 = np.zeros((len(ALL_LINES), k_sys, n_sc), dtype=np.float32)
    b6546 = np.zeros((len(ALL_LINES), k_sys, n_all), dtype=np.float32)

    for li, ln in enumerate(ALL_LINES):
        rows = np.where(meta_tr["line"].to_numpy() == ln)[0]

        # 500-gene systemic basis
        u0 = u_lm_500[ln].astype(np.float64)
        u0 = u0 - float(u0.mean())
        u0 = u0 / max(float(np.linalg.norm(u0)), 1e-8)
        b_list = [u0]
        if len(rows) >= k_sys + 4:
            y5 = row_zscore_np(np.nan_to_num(x_tr[rows][:, scored_col_idx].astype(np.float64), nan=0.0))
            y5_res = y5 - (y5 @ u0)[:, None] * u0[None, :]
            _, _, vt5 = randomized_svd(y5_res, n_components=k_sys - 1, random_state=seed + li)
            for j in range(vt5.shape[0]):
                v = vt5[j].astype(np.float64)
                v = v - float(v.mean())
                for b in b_list:
                    v = v - float(np.dot(v, b)) * b
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-8:
                    b_list.append(v / nrm)
        for j, b in enumerate(b_list[:k_sys]):
            b500[li, j] = b.astype(np.float32)

        # 6,546-gene systemic basis (for subspace-whitened functional twin kernel!)
        u0_6 = u_lm_6546[ln].astype(np.float64)
        u0_6 = u0_6 - float(u0_6.mean())
        u0_6 = u0_6 / max(float(np.linalg.norm(u0_6)), 1e-8)
        b6_list = [u0_6]
        if len(rows) >= k_sys + 4:
            y6 = row_zscore_np(x_src_norm_tr[rows].astype(np.float64))
            y6_res = y6 - (y6 @ u0_6)[:, None] * u0_6[None, :]
            _, _, vt6 = randomized_svd(y6_res, n_components=k_sys - 1, random_state=seed + 20 + li)
            for j in range(vt6.shape[0]):
                v = vt6[j].astype(np.float64)
                v = v - float(v.mean())
                for b in b6_list:
                    v = v - float(np.dot(v, b)) * b
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-8:
                    b6_list.append(v / nrm)
        for j, b in enumerate(b6_list[:k_sys]):
            b6546[li, j] = b.astype(np.float32)

    return b500, b6546


def fit_3way_bilinear_tensor(
    c_obs_tr: np.ndarray,
    y500_obs_tr: np.ndarray,
    meta_tr: pd.DataFrame,
    by_gene_tr: dict[str, dict[str, tuple[int, float]]],
    latent_dim: int = 128,
    n_iters: int = 10,
    lam_z: float = 16.0,
    lam_a: float = 18.0,
    seed: int = 42,
) -> dict:
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    n_lines = len(ALL_LINES)
    d_c = c_obs_tr.shape[1]
    n_sc = y500_obs_tr.shape[1]

    mu_l = np.zeros((n_lines, d_c), dtype=np.float64)
    y500_mu_l = np.zeros((n_lines, n_sc), dtype=np.float64)
    for li, ln in enumerate(ALL_LINES):
        rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
        if len(rows) > 0:
            nc = meta_tr.iloc[rows]["n_cells"].to_numpy(dtype=np.float64)
            w = nc / (nc + 30.0)
            w = w / max(float(w.sum()), 1e-12)
            mu_l[li] = (w[:, None] * c_obs_tr[rows]).sum(axis=0)
            y500_mu_l[li] = (w[:, None] * y500_obs_tr[rows]).sum(axis=0)

    genes = sorted(by_gene_tr.keys())
    g2idx = {g: i for i, g in enumerate(genes)}
    n_g = len(genes)

    gene_obs: list[list[tuple[int, int, float]]] = [[] for _ in range(n_g)]
    line_obs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for g, recs in by_gene_tr.items():
        gi = g2idx[g]
        for ln, (r, nc) in recs.items():
            gene_obs[gi].append((a2i[ln], r, float(nc) / (float(nc) + 30.0)))

    for li, ln in enumerate(ALL_LINES):
        g_l, r_l, w_l = [], [], []
        for g, recs in by_gene_tr.items():
            if ln in recs:
                r, nc = recs[ln]
                g_l.append(g2idx[g])
                r_l.append(r)
                w_l.append(float(nc) / (float(nc) + 30.0))
        line_obs.append((np.asarray(g_l, dtype=np.int64), np.asarray(r_l, dtype=np.int64), np.asarray(w_l, dtype=np.float64)))

    rng = np.random.default_rng(seed)
    z_g = np.zeros((n_g, latent_dim), dtype=np.float64)
    for gi, obs in enumerate(gene_obs):
        ws = sum(w for _, _, w in obs)
        avg = sum(w * (c_obs_tr[r] - mu_l[li]) for li, r, w in obs) / max(ws, 1e-12)
        z_g[gi] = avg[:latent_dim]
    z_g = z_g / np.maximum(np.std(z_g, axis=0, keepdims=True), 1e-6) + 0.02 * rng.standard_normal(z_g.shape)

    A_l = np.zeros((n_lines, d_c, latent_dim), dtype=np.float64)
    eye_k = np.eye(latent_dim, dtype=np.float64)

    for _ in range(n_iters):
        AtA = np.zeros((n_lines, latent_dim, latent_dim), dtype=np.float64)
        for li in range(n_lines):
            g_l, r_l, w_l = line_obs[li]
            if len(g_l) == 0:
                continue
            zl = z_g[g_l]
            cl = c_obs_tr[r_l] - mu_l[li][None, :]
            zw = zl * w_l[:, None]
            A_l[li] = np.linalg.solve(zw.T @ zl + lam_a * eye_k, zw.T @ cl).T
            AtA[li] = A_l[li].T @ A_l[li]

        for gi, obs in enumerate(gene_obs):
            lhs = lam_z * eye_k.copy()
            rhs = np.zeros(latent_dim, dtype=np.float64)
            for li, r, w in obs:
                lhs += w * AtA[li]
                rhs += w * (A_l[li].T @ (c_obs_tr[r] - mu_l[li]))
            z_g[gi] = np.linalg.solve(lhs, rhs)
        z_g = z_g / np.maximum(np.std(z_g, axis=0, keepdims=True), 1e-6)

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
        A_l[li] = np.linalg.solve(zw.T @ zl + lam_a * eye_k, zw.T @ cl).T
        AtA[li] = A_l[li].T @ A_l[li]
        W500_l[li] = np.linalg.solve(zw.T @ zl + (lam_a * 1.2) * eye_k, zw.T @ y5)

    return {
        "mu_l": mu_l, "y500_mu_l": y500_mu_l, "A_l": A_l, "AtA": AtA,
        "W500_l": W500_l, "lam_z": lam_z, "latent_dim": latent_dim,
    }


def infer_tensor_and_dual_twins(
    tensor_model: dict,
    meta_q: pd.DataFrame,
    by_gene_src: dict[str, dict[str, tuple[int, float]]],
    c_src: np.ndarray,
    x_orth_src: np.ndarray,
    meta_bank: pd.DataFrame,
    y500_bank_z: np.ndarray,
    c_bank: np.ndarray,
    x_orth_bank: np.ndarray,
    by_gene_bank: dict[str, dict[str, tuple[int, float]]],
    top_k_twins: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact-LOO 3-way tensor latent ``z_q``, tensor pred ``y_tensor``,
    latent-space twin ``y_twin``, AND subspace-whitened cross-line kernel twin ``y_ortho_twin``!
    """
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    mu_l, y500_mu_l = tensor_model["mu_l"], tensor_model["y500_mu_l"]
    A_l, AtA, W500_l = tensor_model["A_l"], tensor_model["AtA"], tensor_model["W500_l"]
    lam_z, k_dim = tensor_model["lam_z"], tensor_model["latent_dim"]
    eye_k = np.eye(k_dim, dtype=np.float64)
    n_sc = y500_bank_z.shape[1]

    z_cache: dict[tuple[str, str | None], np.ndarray] = {}

    def _infer_z(g_str: str, exclude_line: str | None, bg: dict, c_mat: np.ndarray, use_cache: bool) -> np.ndarray:
        key = (g_str, exclude_line)
        if use_cache and key in z_cache:
            return z_cache[key]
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
        res = np.linalg.solve(lhs, rhs) if n_used > 0 else np.zeros(k_dim, dtype=np.float64)
        if use_cache:
            z_cache[key] = res
        return res

    # Precompute bank latents & subspace-whitened cross-line embeddings per target line
    bank_by_line = {}
    for ln in ALL_LINES:
        rows = np.where(meta_bank["line"].to_numpy() == ln)[0]
        if len(rows) == 0:
            continue
        z_b = np.zeros((len(rows), k_dim), dtype=np.float64)
        o_b = np.zeros((len(rows), x_orth_bank.shape[1]), dtype=np.float32)
        w_b = np.zeros(len(rows), dtype=np.float64)
        g_b = []
        for idx_l, r in enumerate(rows):
            g_str = str(meta_bank.loc[r, "target_gene"])
            g_b.append(g_str)
            nc = float(meta_bank.loc[r, "n_cells"])
            w_b[idx_l] = nc / (nc + 30.0)
            zv = _infer_z(g_str, ln, by_gene_bank, c_bank, True)
            if np.linalg.norm(zv) < 1e-8:
                zv = _infer_z(g_str, None, by_gene_bank, c_bank, True)
            z_b[idx_l] = zv
            # Average subspace-whitened vectors across OTHER lines for this bank gene
            recs = by_gene_bank.get(g_str, {})
            acc = np.zeros(x_orth_bank.shape[1], dtype=np.float64)
            ws = 0.0
            for s_ln, (sr, s_nc) in recs.items():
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
        zn = z_b / np.maximum(np.linalg.norm(z_b, axis=1, keepdims=True), 1e-8)
        bank_by_line[ln] = (rows, zn, o_b, w_b, g_b)

    n_q = len(meta_q)
    z_q = np.zeros((n_q, k_dim), dtype=np.float32)
    y_tensor = np.zeros((n_q, n_sc), dtype=np.float32)
    y_twin = np.zeros((n_q, n_sc), dtype=np.float32)
    y_otwin = np.zeros((n_q, n_sc), dtype=np.float32)
    twin_stats = np.zeros((n_q, 6), dtype=np.float32)

    same_bank = by_gene_src is by_gene_bank
    for i, (tl, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        t_ln, g_str = str(tl), str(g)
        t_li = a2i[t_ln]
        zv = _infer_z(g_str, t_ln, by_gene_src, c_src, same_bank)
        z_q[i] = zv.astype(np.float32)
        pred5 = y500_mu_l[t_li] + zv @ W500_l[t_li]
        pc = pred5 - float(np.mean(pred5))
        y_tensor[i] = (pc / max(float(np.std(pc)), 1e-8)).astype(np.float32)

        # Query's subspace-whitened cross-line vector across OTHER lines
        q_orth = np.zeros(x_orth_src.shape[1], dtype=np.float64)
        ws = 0.0
        for s_ln, (sr, s_nc) in by_gene_src.get(g_str, {}).items():
            if s_ln == t_ln:
                continue
            sw = float(s_nc) / (float(s_nc) + 30.0)
            q_orth += sw * x_orth_src[sr]
            ws += sw
        qn = float(np.linalg.norm(q_orth))
        q_orth_u = (q_orth / qn).astype(np.float32) if qn > 1e-8 else None

        zn_norm = float(np.linalg.norm(zv))
        twin_stats[i, 5] = math.log1p(zn_norm)
        if t_ln not in bank_by_line:
            continue
        b_rows, b_zn, b_ob, b_w, b_g = bank_by_line[t_ln]
        self_mask = np.array([bg_s == g_str for bg_s in b_g], dtype=bool)

        # 1. Latent Tensor Twin
        if zn_norm > 1e-8:
            sims = b_zn @ (zv / zn_norm)
            sims[self_mask] = -2.0
            k_eff = min(top_k_twins, len(sims))
            ti = np.argpartition(-sims, k_eff - 1)[:k_eff]
            ti = ti[np.argsort(-sims[ti])]
            ts = sims[ti]
            val = ts > 0.05
            if np.any(val):
                vi, vs = ti[val], ts[val]
                wt = np.exp(8.0 * (vs - float(vs[0]))) * b_w[vi] * np.maximum(vs, 0.0)
                wt = wt / max(float(wt.sum()), 1e-12)
                tw = wt @ y500_bank_z[b_rows[vi]]
                twc = tw - float(np.mean(tw))
                y_twin[i] = (twc / max(float(np.std(twc)), 1e-8)).astype(np.float32)
                twin_stats[i, 0] = float(vs[0])
                twin_stats[i, 1] = float(np.mean(vs[: min(5, len(vs))]))
                twin_stats[i, 2] = (1.0 / max(float(np.sum(wt * wt)), 1e-6)) / float(top_k_twins)

        # 2. Subspace-Whitened Cross-Line Functional Kernel Twin!
        if q_orth_u is not None:
            osims = (b_ob @ q_orth_u).astype(np.float64)
            osims[self_mask] = -2.0
            k_eff = min(top_k_twins, len(osims))
            ti = np.argpartition(-osims, k_eff - 1)[:k_eff]
            ti = ti[np.argsort(-osims[ti])]
            ts = osims[ti]
            val = ts > 0.04
            if np.any(val):
                vi, vs = ti[val], ts[val]
                wt = np.exp(12.0 * (vs - float(vs[0]))) * b_w[vi] * np.maximum(vs, 0.0)
                wt = wt / max(float(wt.sum()), 1e-12)
                tw = wt @ y500_bank_z[b_rows[vi]]
                twc = tw - float(np.mean(tw))
                y_otwin[i] = (twc / max(float(np.std(twc)), 1e-8)).astype(np.float32)
                twin_stats[i, 3] = float(vs[0])
                twin_stats[i, 4] = float(np.mean(vs[: min(5, len(vs))]))

    return z_q, y_tensor, y_twin, y_otwin, twin_stats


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


class SystemaTensorV2(nn.Module):
    """Residual 8-Axis Orthogonal Subspace + 3-Way Bilinear Tensor + Subspace-Whitened Kernel Twin Network."""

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
        self.src_proj = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.src_line_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)

        self.tensor_proj = nn.Sequential(
            nn.Linear(z_dim + 6, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
        )
        self.tg_proj = nn.Sequential(
            nn.Linear(tg_dim + cond_dim, d_model), nn.LayerNorm(d_model), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
        )
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.tok_type = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)

        self.blocks = nn.ModuleList([PreLNBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)

        self.fuse_mlp = nn.Sequential(
            nn.Linear(d_model * 4, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )

        # Zero-initialized 8-Axis Orthogonal Subspace Residual Correction Head!
        self.sys_delta_head = nn.Sequential(
            nn.Linear(384 + cond_dim + 6 * k_sys, 128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, k_sys),
        )
        nn.init.zeros_(self.sys_delta_head[-1].weight)
        nn.init.zeros_(self.sys_delta_head[-1].bias)

        # Residual 500-gene specific rewiring head
        self.spec_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(384, n_scored))

        # Per-source adaptive gating over 6 exact-LOO Ridge skips & 6 raw500 skips
        self.src_ridge_gate = nn.Linear(384, 6)
        self.src_raw_gate = nn.Linear(384, 6)
        # Positive convex/softplus blend over [p_ridge, p_raw, y_tensor, y_twin, y_otwin, spec_res]
        self.branch_gate = nn.Linear(384, 6)
        self.aux_head = nn.Linear(384, aux_dim)

    def forward(
        self,
        src_tok: torch.Tensor,
        src_raw5: torch.Tensor,
        src_ridge: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_sys_c: torch.Tensor,
        z_tensor: torch.Tensor,
        y_tensor: torch.Tensor,
        y_twin: torch.Tensor,
        y_otwin: torch.Tensor,
        twin_stats: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        u_sys_tgt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = src_tok.size(0)
        h_src = self.src_proj(src_tok) + self.src_line_emb
        h_ten = self.tensor_proj(torch.cat([z_tensor, twin_stats], dim=-1)).unsqueeze(1) + self.tok_type[:, 0:1]
        h_tg = self.tg_proj(torch.cat([tg_feat, base_cond], dim=-1)).unsqueeze(1) + self.tok_type[:, 1:2]
        h_cls = self.cls_tok.expand(bsz, -1, -1) + self.tok_type[:, 2:3]

        seq = torch.cat([h_src, h_ten, h_tg, h_cls], dim=1)
        pad_src = src_mask < 0.5
        kpm = torch.cat([pad_src, torch.zeros((bsz, 3), dtype=torch.bool, device=src_tok.device)], dim=1)
        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=kpm)
        seq = self.norm_out(seq)

        we = src_w * src_mask
        wn = we / we.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_s_pool = (wn.unsqueeze(-1) * seq[:, :6, :]).sum(dim=1)
        h_fuse = self.fuse_mlp(torch.cat([seq[:, 8, :], seq[:, 6, :], seq[:, 7, :], h_s_pool], dim=-1))

        # Calibrated skips (100% full variance preserved!)
        logits_r = (self.src_ridge_gate(h_fuse) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        w_r = torch.softmax(logits_r, dim=-1) * src_mask
        w_r = w_r / w_r.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_ridge = (w_r.unsqueeze(-1) * src_ridge).sum(dim=1)

        logits_x = (self.src_raw_gate(h_fuse) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        w_x = torch.softmax(logits_x, dim=-1) * src_mask
        w_x = w_x / w_x.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_raw = (w_x.unsqueeze(-1) * src_raw5).sum(dim=1)

        g = F.softplus(self.branch_gate(h_fuse))
        y_backbone = (
            (1.0 + g[:, 0:1]) * p_ridge
            + 0.25 * g[:, 1:2] * p_raw
            + 0.35 * g[:, 2:3] * y_tensor
            + 0.35 * g[:, 3:4] * y_twin
            + 0.45 * g[:, 4:5] * y_otwin
            + g[:, 5:6] * self.spec_head(h_fuse)
        )

        # Residual 8-Axis Orthogonal Subspace systemic adjustment (scaled by sqrt(500) to match unit-std gene space!)
        src_sys_flat = (src_sys_c * src_mask.unsqueeze(-1)).reshape(bsz, -1)
        delta_c = self.sys_delta_head(torch.cat([h_fuse, base_cond, src_sys_flat], dim=-1))
        y_sys_delta = torch.bmm(delta_c.unsqueeze(1), u_sys_tgt).squeeze(1) * math.sqrt(500.0) * 0.25

        out_sc = y_backbone + y_sys_delta
        return out_sc, self.aux_head(h_fuse)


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


def systema_v2_loss(
    pred: torch.Tensor,
    out_aux: torch.Tensor,
    y_norm: torch.Tensor,
    y_spec_norm: torch.Tensor,
    y_aux: torch.Tensor,
    y_mask: torch.Tensor,
    u_sys_tgt: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (pred * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (pred - pm) * y_mask
    pn = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r_glob = (pn * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    loss_glob = (weights * (1.0 - r_glob)).sum() / weights.sum().clamp(min=1e-6)
    loss_mse = (weights * (((pn - y_norm) ** 2) * y_mask).sum(dim=1) / cnt.squeeze(1)).sum() / weights.sum().clamp(min=1e-6)

    # Gentle orthogonal-subspace orthogonal perturbation-specific Pearson
    proj_c = torch.bmm(u_sys_tgt, pn.unsqueeze(-1)).squeeze(-1)
    p_sp = pn - torch.bmm(proj_c.unsqueeze(1), u_sys_tgt).squeeze(1)
    psm = (p_sp * y_mask).sum(dim=1, keepdim=True) / cnt
    psc = (p_sp - psm) * y_mask
    psn = psc / torch.sqrt((psc * psc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r_spec = (psn * y_spec_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    loss_spec = (weights * (1.0 - r_spec)).sum() / weights.sum().clamp(min=1e-6)

    loss_aux = torch.mean((out_aux - y_aux) ** 2)
    return loss_glob + 0.12 * loss_mse + 0.12 * loss_spec + 0.15 * loss_aux


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"=== Step 41b: orthogonal-subspace-Tensor v2 (Residual 8-Axis + Whitened Kernel Twins) | device={device} ===", flush=True)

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
    n_splits, n_seeds, n_epochs, swa_start, batch_size = 10, 4, 100, 72, 128
    k_sys, z_dim = 8, 128
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    out_dir = Path("/kaggle/working") if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt_step41b_systema_tensor_v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    f_env = os.environ.get("SYS2_FOLDS", "").strip()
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
        _, s_t, vt_big = randomized_svd(x_rn_c, n_components=256, random_state=42 + fold_id)
        vt_tok, vt_ten, vt_aux = vt_big[:96], vt_big[:192], vt_big[:256]

        v_gene = vt_tok[:64].T * np.sqrt(np.maximum(s_t[:64], 1e-8))[None, :]
        v_gene = v_gene / np.maximum(np.std(v_gene, axis=0, keepdims=True), 1e-6)
        b_z = (b_mat_all - b_mat_all.mean(axis=0, keepdims=True)) / np.maximum(b_mat_all.std(axis=0, keepdims=True), 1e-6)
        tg_emb = np.hstack([v_gene, b_z, np.ones((len(gene_cols), 1), dtype=np.float64)]).astype(np.float32)
        x_mean_tr = np.mean(x_src_norm_tr, axis=0, keepdims=True)

        # Rank-8 Orthogonal Subspace bases in BOTH 500-gene and 6,546-gene spaces
        sys_b500, sys_b6546 = build_systema_bases_6546_and_500(
            x_tr, x_src_norm_tr, meta_tr, scored_col_idx, u_lm_500, u_lm_6546, k_sys=k_sys, seed=100 + fold_id
        )

        # Compute subspace-whitened 6,546-gene representations (projected orthogonal to each line's 8 systemic PCs!)
        def _whiten_6546(x_mat: np.ndarray, mdf: pd.DataFrame) -> np.ndarray:
            out = np.zeros_like(x_mat, dtype=np.float32)
            for li, ln in enumerate(ALL_LINES):
                rows = np.where(mdf["line"].to_numpy() == ln)[0]
                if len(rows) == 0:
                    continue
                sub = row_zscore_np(x_mat[rows])
                u6 = sys_b6546[li].astype(np.float64)
                res = sub - (sub @ u6.T) @ u6
                res = res / np.maximum(np.linalg.norm(res, axis=1, keepdims=True), 1e-8)
                out[rows] = res.astype(np.float32)
            return out

        x_orth_tr = _whiten_6546(x_src_norm_tr, meta_tr)
        x_orth_full = _whiten_6546(x_src_norm_full, meta_df)

        # Fit 3-Way Masked Bilinear Tensor + Dual Functional Twins (Latent Twin + Subspace-Whitened Twin!)
        c_obs_tr = (x_src_norm_tr - x_mean_tr) @ vt_ten.T
        c_obs_full = (x_src_norm_full - x_mean_tr) @ vt_ten.T
        tensor_model = fit_3way_bilinear_tensor(
            c_obs_tr, y500_tr_z, meta_tr, by_gene_tr,
            latent_dim=z_dim, n_iters=10, lam_z=16.0, lam_a=18.0, seed=42 + fold_id,
        )
        z_tr, yten_tr, ytw_tr, yotw_tr, tws_tr = infer_tensor_and_dual_twins(
            tensor_model, meta_use, by_gene_tr, c_obs_tr, x_orth_tr, meta_tr, y500_tr_z, c_obs_tr, x_orth_tr, by_gene_tr,
        )
        z_va, yten_va, ytw_va, yotw_va, tws_va = infer_tensor_and_dual_twins(
            tensor_model, meta_va, by_gene_tr, c_obs_tr, x_orth_tr, meta_tr, y500_tr_z, c_obs_tr, x_orth_tr, by_gene_tr,
        )
        z_te, yten_te, ytw_te, yotw_te, tws_te = infer_tensor_and_dual_twins(
            tensor_model, test_df, by_gene_full, c_obs_full, x_orth_full, meta_df, y500_full_z, c_obs_full, x_orth_full, by_gene_full,
        )

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        sc_otw, _ = score_pearson(y_va_true, yotw_va.astype(np.float64), tg_va, scored_genes)

        z_sd = np.maximum(z_tr.std(axis=0, keepdims=True), 1e-6)
        z_tr, z_va, z_te = (z_tr / z_sd).astype(np.float32), (z_va / z_sd).astype(np.float32), (z_te / z_sd).astype(np.float32)

        ridge_tr, ridge_va, ridge_te = build_per_source_loo_ridge(
            meta_use, meta_va, test_df, x_tr, x_imp_tr, x_imp_full,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )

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
                    sc_coords = (sys_b500[si] @ v5z).astype(np.float32) / math.sqrt(float(n_sc))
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

        y_raw = x_tr[use_pos][:, scored_col_idx].astype(np.float64)
        y_mask_tr = ~np.isnan(y_raw)
        for ii, gg in enumerate(meta_use["target_gene"]):
            si = sg2i.get(str(gg))
            if si is not None:
                y_mask_tr[ii, si] = False
        y_tr_zero = np.where(y_mask_tr, y_raw, 0.0).astype(np.float32)
        y_tr_norm = np.zeros_like(y_tr_zero)
        y_spec_norm = np.zeros_like(y_tr_zero)
        for ii in range(len(y_tr_zero)):
            m = y_mask_tr[ii]
            if m.sum() >= 2:
                v = y_tr_zero[ii, m]
                vc = v - float(v.mean())
                sd = float(np.sqrt(np.mean(vc * vc)))
                if sd > 1e-8:
                    y_tr_norm[ii, m] = vc / sd
                    li = int(pk_tr["tgt_li"][ii])
                    u_b = sys_b500[li].astype(np.float64)
                    y_sp = y_tr_norm[ii].astype(np.float64) - ((u_b @ y_tr_norm[ii].astype(np.float64)) @ u_b)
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

        t_bases = torch.from_numpy(sys_b500).to(device)
        t_stok = torch.from_numpy(pk_tr["src_tok"]).to(device)
        t_sraw = torch.from_numpy(pk_tr["src_raw5"]).to(device)
        t_sridge = torch.from_numpy(ridge_tr).to(device)
        t_smask = torch.from_numpy(pk_tr["src_mask"]).to(device)
        t_sw = torch.from_numpy(pk_tr["src_w"]).to(device)
        t_ssys = torch.from_numpy(pk_tr["src_sys_c"]).to(device)
        t_z = torch.from_numpy(z_tr).to(device)
        t_yten = torch.from_numpy(yten_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_yotw = torch.from_numpy(yotw_tr).to(device)
        t_tws = torch.from_numpy(tws_tr).to(device)
        t_tgf = torch.from_numpy(pk_tr["tg_feat"]).to(device)
        t_cond = torch.from_numpy(pk_tr["base_cond"]).to(device)
        t_tli = torch.from_numpy(pk_tr["tgt_li"]).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_ysp = torch.from_numpy(y_spec_norm).to(device)
        t_yaux = torch.from_numpy(y_aux_tr).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_w = torch.from_numpy(w_tr).to(device)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, z_arr, yten_arr, ytw_arr, yotw_arr, tws_arr):
            net.eval()
            n_q = len(r_arr)

            def _run(idx_a, m_over):
                outs = []
                for st in range(0, len(idx_a), 256):
                    sub = idx_a[st : st + 256]
                    tli_t = torch.from_numpy(pk["tgt_li"][sub]).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, _ = net(
                            torch.from_numpy(pk["src_tok"][sub]).to(device),
                            torch.from_numpy(pk["src_raw5"][sub]).to(device),
                            torch.from_numpy(r_arr[sub]).to(device),
                            torch.from_numpy(m_over[st : st + 256]).to(device),
                            torch.from_numpy(pk["src_w"][sub]).to(device),
                            torch.from_numpy(pk["src_sys_c"][sub]).to(device),
                            torch.from_numpy(z_arr[sub]).to(device),
                            torch.from_numpy(yten_arr[sub]).to(device),
                            torch.from_numpy(ytw_arr[sub]).to(device),
                            torch.from_numpy(yotw_arr[sub]).to(device),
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
            seed_c = 8000 + fold_id * 67 + s_i * 163
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = SystemaTensorV2(
                tok_dim=pk_tr["src_tok"].shape[-1], z_dim=z_dim, tg_dim=tg_emb.shape[1],
                cond_dim=pk_tr["base_cond"].shape[-1], k_sys=k_sys, n_scored=n_sc,
                aux_dim=256, d_model=256, n_heads=8, n_layers=4, dropout=0.16,
            ).to(device)
            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.06)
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
                    keep_tw = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ytw.dtype)
                    keep_otw = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_yotw.dtype)
                    u_b = t_bases[t_tli[idx]]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        po, pa = model(
                            stok, t_sraw[idx], t_sridge[idx], sm, t_sw[idx], t_ssys[idx],
                            zb, t_yten[idx], t_ytw[idx] * keep_tw, t_yotw[idx] * keep_otw,
                            t_tws[idx], t_tgf[idx], t_cond[idx], u_b,
                        )
                        loss = systema_v2_loss(
                            po.float(), pa.float(), t_yn[idx], t_ysp[idx], t_yaux[idx], t_ym[idx], u_b, t_w[idx]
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

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, z_va, yten_va, ytw_va, yotw_va, tws_va)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, z_te, yten_te, ytw_te, yotw_te, tws_te)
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
            f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): whitenedTwin={sc_otw:.5f} | full={sc_f:.5f} | {n_seeds}-seed orthogonal-subspace-v2+TTA={sc_t:.5f}",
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

    print(f"\n=== Step 41b orthogonal-subspace-Tensor v2 Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} orthogonal-subspace-v2 nets + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step41b_gpu_systema_tensor_v2_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_systema_tensor_v2.json").write_text(
        json.dumps({"step41b_systema_tensor_v2": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-073_step41b_gpu_systema_tensor_v2.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

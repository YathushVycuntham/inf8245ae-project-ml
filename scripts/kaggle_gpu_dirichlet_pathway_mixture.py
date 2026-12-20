"""Kaggle GPU Trainer — Step 48: Variational Dirichlet-Process Pathway Mixture Network.

True Generative + Variational Bayesian Dirichlet Architecture (maximally orthogonal to Steps 2-47):
  1. **Fold-Strict Multi-Scale Variational Dirichlet-Process Mixture (DPMM)**:
     - Fits 2-scale stick-breaking Variational Dirichlet-Process Gaussian Mixtures (`K=24` coarse
       biological programs & `K=64` fine protein complexes) strictly on fold-training subspace-whitened
       signatures (`x_orth_tr` SVD-48).
     - Computes multi-source Bayes posterior responsibilities `q24(k|x_src)`, `q64(k|x_src)`,
       Dirichlet posterior entropy, inter-source Jensen-Shannon divergence, and leave-self-out
       target-line generative posterior predictive profiles (`y_dpmm24`, `y_dpmm64`).
  2. **Closed-Form Dirichlet-Regime-Conditioned Bayesian Shrinkage Ridge (`y_dir_ridge`)**:
     - Fits per-regime MAP shrinkage Ridge deltas `dW_k` around global target-line Ridge weighted
       by `q24(k)`, with exact analytical LOO hat-matrix correction on training rows (zero leakage!).
  3. **Reparameterized Variational Dirichlet-Latent Neural Refiner (`torch.distributions.Dirichlet.rsample`)**:
     - Samples BOTH:
       (a) Pathway simplex weights `pi_path ~ Dirichlet(alpha_path(x))` over 32 learnable line-specific
           pathway dictionaries `Phi[line, 32, 500]`, regularized by exact analytical KL(Dir(alpha) || Dir(a0)), AND
       (b) Anchor mixture weights `w_mix ~ Dirichlet(alpha_mix(x))` over the 6 orthogonal anchors
           `[y_ridge, y_dir_ridge, y_dpmm24, y_dpmm64, y_cpx, y_tw]`.
     - Pure float32 + SWA + 16-sample MC Dirichlet Posterior Averaging + Jackknife TTA +
       Cédric's 5 EDA features + bounded 1D `sqrt(500) * u_lm`.

Strictly uses ONLY the 6 official competition files, exact `cross_line_10fold` parity.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.mixture import BayesianGaussianMixture
from sklearn.utils.extmath import randomized_svd
from torch import nn
from torch.distributions import Dirichlet, kl_divergence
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
    rng = np.random.default_rng(seed)

    gene_groups: dict[str, list[tuple[int, int]]] = {}
    for row_idx, gene, line in zip(scored_meta.index, scored_meta["target_gene"], scored_meta["line"]):
        gene_groups.setdefault(str(gene), []).append((int(row_idx), line_to_idx[str(line)]))

    genes = list(gene_groups.keys())
    rng.shuffle(genes)
    genes.sort(key=lambda g: len(gene_groups[g]), reverse=True)
    for gene in genes:
        entries = gene_groups[gene]
        rng.shuffle(entries)
        used: set[int] = set()
        for row_idx, li in entries:
            cands = [f for f in range(n_splits) if f not in used] or list(range(n_splits))
            best = min(cands, key=lambda f: (int(counts[f, li]), int(totals[f]), int(rng.integers(0, 1_000_000))))
            folds[row_idx] = best
            counts[best, li] += 1
            totals[best] += 1
            used.add(best)
    return folds


def row_zscore_np(arr: np.ndarray) -> np.ndarray:
    c = arr - np.mean(arr, axis=1, keepdims=True)
    sd = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    return c / np.maximum(sd, 1e-8)


def row_zscore_torch(x: torch.Tensor) -> torch.Tensor:
    c = x - x.mean(dim=-1, keepdim=True)
    sd = torch.sqrt((c * c).mean(dim=-1, keepdim=True) + 1e-8)
    return c / sd


def soft_row_norm(arr: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    rms = np.sqrt(np.mean(arr * arr, axis=1, keepdims=True))
    med = float(np.median(rms)) if len(rms) > 0 else 1.0
    return arr / np.maximum(np.power(np.maximum(rms, 1e-6), alpha), 0.1 * max(med, 1e-6) ** alpha)


def score_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    g2i = {g: i for i, g in enumerate(scored_genes)}
    out = np.zeros(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        m = ~np.isnan(y_true[i])
        si = g2i.get(target_genes[i])
        if si is not None:
            m[si] = False
        if m.sum() < 2:
            continue
        yt = y_true[i, m]
        yp = y_pred[i, m]
        ytc = yt - yt.mean()
        ypc = yp - yp.mean()
        den = float(np.linalg.norm(ytc) * np.linalg.norm(ypc))
        if den > 1e-12:
            out[i] = float(np.dot(ytc, ypc) / den)
    return float(out.mean()), out


def _weighted_ridge_and_loo(
    x_mat: np.ndarray, y_mat: np.ndarray, w_vec: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_r, d = x_mat.shape
    sw = np.sqrt(np.maximum(w_vec, 1e-8))
    xw = x_mat * sw[:, None]
    yw = y_mat * sw[:, None]
    gram = xw.T @ xw + lam * np.eye(d, dtype=np.float64)
    gram_inv = np.linalg.inv(gram)
    coef = gram_inv @ (xw.T @ yw)
    yhat = x_mat @ coef
    h_diag = np.einsum("ij,jk,ik->i", xw, gram_inv, xw)
    denom = np.maximum(1.0 - h_diag, 0.05)[:, None]
    loo = yhat - (h_diag[:, None] / denom) * (y_mat - yhat)
    return coef, loo, h_diag


def build_per_source_loo_ridge(
    meta_use: pd.DataFrame,
    meta_va: pd.DataFrame,
    test_df: pd.DataFrame,
    x_tr_raw: np.ndarray,
    x_imp_tr: np.ndarray,
    x_imp_full: np.ndarray,
    by_gene_tr: dict[str, dict[str, tuple[int, float]]],
    by_gene_full: dict[str, dict[str, tuple[int, float]]],
    scored_col_idx: np.ndarray,
    scored_genes: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_sc = len(scored_genes)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    sg2i = {g: i for i, g in enumerate(scored_genes)}
    r_tr = np.zeros((len(meta_use), 6, n_sc), dtype=np.float32)
    r_va = np.zeros((len(meta_va), 6, n_sc), dtype=np.float32)
    r_te = np.zeros((len(test_df), 6, n_sc), dtype=np.float32)

    use_lookup: dict[tuple[str, str], int] = {
        (str(ln), str(g)): i for i, (ln, g) in enumerate(zip(meta_use["line"], meta_use["target_gene"]))
    }
    va_by_line = {ln: np.where(meta_va["line"].to_numpy() == ln)[0] for ln in ALL_LINES}
    te_by_line = {ln: np.where(test_df["line"].to_numpy() == ln)[0] for ln in ALL_LINES}

    for s_ln in ALL_LINES:
        si = a2i[s_ln]
        s_rows = [v[s_ln][0] for v in by_gene_tr.values() if s_ln in v]
        if len(s_rows) < 40:
            continue
        x_s_all = soft_row_norm(x_imp_tr[s_rows], 0.5)
        mu_s = x_s_all.mean(axis=0, keepdims=True)
        _, _, vt_s = randomized_svd(x_s_all - mu_s, n_components=min(96, len(s_rows) - 2), random_state=42)

        def proj(arr: np.ndarray) -> np.ndarray:
            rn = soft_row_norm(arr, 0.5)
            z = (rn - mu_s) @ vt_s.T
            return np.hstack([z, np.ones((len(z), 1), dtype=np.float64)])

        for t_ln in ALL_LINES:
            if t_ln == s_ln:
                continue
            p_src, p_tgt, p_w, p_g = [], [], [], []
            for g, mp in by_gene_tr.items():
                if s_ln in mp and t_ln in mp:
                    sr, snc = mp[s_ln]
                    tr, tnc = mp[t_ln]
                    p_src.append(sr)
                    p_tgt.append(tr)
                    p_w.append((snc / (snc + 30.0)) * (tnc / (tnc + 30.0)))
                    p_g.append(g)
            if len(p_src) < 25:
                continue

            xp = proj(x_imp_tr[p_src])
            y_raw = x_tr_raw[p_tgt][:, scored_col_idx].astype(np.float64)
            yp = np.zeros_like(y_raw)
            for ii, g in enumerate(p_g):
                m = ~np.isnan(y_raw[ii])
                gi = sg2i.get(g)
                if gi is not None:
                    m[gi] = False
                if m.sum() >= 2:
                    v = y_raw[ii, m]
                    vc = v - v.mean()
                    sd = float(np.sqrt(np.mean(vc * vc)))
                    if sd > 1e-8:
                        yp[ii, m] = vc / sd
            wv = np.array(p_w, dtype=np.float64)
            lam = 35.0 if (s_ln in EXTRA_LINES or t_ln in EXTRA_LINES) else 25.0
            coef, loo, _ = _weighted_ridge_and_loo(xp, yp, wv, lam=lam)
            loo_z = row_zscore_np(loo).astype(np.float32)
            for ii, g in enumerate(p_g):
                ui = use_lookup.get((t_ln, g))
                if ui is not None:
                    r_tr[ui, si] = loo_z[ii]

            va_idx_l = va_by_line.get(t_ln, np.array([], dtype=np.int64))
            va_q, va_sr = [], []
            for qi in va_idx_l:
                g = str(meta_va.iloc[qi]["target_gene"])
                if g in by_gene_tr and s_ln in by_gene_tr[g]:
                    va_q.append(qi)
                    va_sr.append(by_gene_tr[g][s_ln][0])
            if va_q:
                r_va[va_q, si] = row_zscore_np(proj(x_imp_tr[va_sr]) @ coef).astype(np.float32)

            te_idx_l = te_by_line.get(t_ln, np.array([], dtype=np.int64))
            te_q, te_sr = [], []
            for qi in te_idx_l:
                g = str(test_df.iloc[qi]["target_gene"])
                if g in by_gene_full and s_ln in by_gene_full[g]:
                    te_q.append(qi)
                    te_sr.append(by_gene_full[g][s_ln][0])
            if te_q:
                r_te[te_q, si] = row_zscore_np(proj(x_imp_full[te_sr]) @ coef).astype(np.float32)

    return r_tr, r_va, r_te


def _log_gauss_diag(z: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Exact diagonal-covariance Gaussian log-density [N, K]."""
    d = z.shape[1]
    inv_c = 1.0 / np.maximum(covs, 1e-6)  # [K, D]
    log_det = np.sum(np.log(np.maximum(covs, 1e-6)), axis=1)  # [K]
    # -0.5 * (d*log(2pi) + log_det + sum((z - mu)^2 / cov))
    z2 = (z * z) @ inv_c.T
    zm = z @ (means * inv_c).T
    m2 = np.sum((means * means) * inv_c, axis=1)
    quad = z2 - 2.0 * zm + m2[None, :]
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det[None, :] + quad)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def fit_and_infer_dpmm_and_dir_ridge(
    meta_tr: pd.DataFrame,
    meta_use: pd.DataFrame,
    meta_va: pd.DataFrame,
    test_df: pd.DataFrame,
    x_tr_raw: np.ndarray,
    x_orth_tr: np.ndarray,
    x_orth_full: np.ndarray,
    y500_tr_z: np.ndarray,
    y500_full_z: np.ndarray,
    by_gene_tr: dict[str, dict[str, tuple[int, float]]],
    by_gene_full: dict[str, dict[str, tuple[int, float]]],
    scored_col_idx: np.ndarray,
    scored_genes: list[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Fit fold-strict 2-scale Variational Dirichlet-Process Mixtures (K=24, K=64) +
    Dirichlet-Regime-Conditioned Bayesian Shrinkage Ridge (with exact LOO on train!)."""
    n_sc = len(scored_genes)
    sg2i = {g: i for i, g in enumerate(scored_genes)}

    # 1. Fit 48-dim SVD strictly on fold-training subspace-whitened responses
    mu_o = x_orth_tr.mean(axis=0, keepdims=True).astype(np.float64)
    _, _, vt_o = randomized_svd(x_orth_tr.astype(np.float64) - mu_o, n_components=48, random_state=42)
    z_tr_all = (x_orth_tr.astype(np.float64) - mu_o) @ vt_o.T
    z_sd = np.maximum(z_tr_all.std(axis=0, keepdims=True), 1e-6)
    z_tr_all = z_tr_all / z_sd
    z_full_all = ((x_orth_full.astype(np.float64) - mu_o) @ vt_o.T) / z_sd

    # 2. Fit 2-scale Variational Dirichlet-Process Gaussian Mixtures (strictly fold-local!)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dpmm24 = BayesianGaussianMixture(
            n_components=24,
            covariance_type="diag",
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=2.5,
            reg_covar=1e-3,
            max_iter=180,
            n_init=1,
            random_state=42,
        ).fit(z_tr_all)
        dpmm64 = BayesianGaussianMixture(
            n_components=64,
            covariance_type="diag",
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=4.0,
            reg_covar=1e-3,
            max_iter=180,
            n_init=1,
            random_state=142,
        ).fit(z_tr_all)

    def _row_post(model: BayesianGaussianMixture, z_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        log_lik = _log_gauss_diag(z_mat, model.means_, model.covariances_)
        log_pi = np.log(np.maximum(model.weights_, 1e-12))[None, :]
        q = _softmax_rows(log_lik + log_pi)
        return log_lik, q

    ll24_tr, q24_bank_tr = _row_post(dpmm24, z_tr_all)
    ll64_tr, q64_bank_tr = _row_post(dpmm64, z_tr_all)
    ll24_full, q24_bank_full = _row_post(dpmm24, z_full_all)
    ll64_full, q64_bank_full = _row_post(dpmm64, z_full_all)

    log_pi24 = np.log(np.maximum(dpmm24.weights_, 1e-12))
    log_pi64 = np.log(np.maximum(dpmm64.weights_, 1e-12))

    # Helper: multi-source Bayes posterior responsibilities + leave-self-out DPMM predictive profile
    def _infer_split(
        mdf: pd.DataFrame,
        bg_src: dict[str, dict[str, tuple[int, float]]],
        ll24_src: np.ndarray,
        ll64_src: np.ndarray,
        z_src_all: np.ndarray,
        bank_meta: pd.DataFrame,
        bank_y500: np.ndarray,
        bank_q24: np.ndarray,
        bank_q64: np.ndarray,
    ) -> dict[str, np.ndarray]:
        n_q = len(mdf)
        q24_q = np.zeros((n_q, 24), dtype=np.float32)
        q64_q = np.zeros((n_q, 64), dtype=np.float32)
        d_stats = np.zeros((n_q, 6), dtype=np.float32)
        y_d24 = np.zeros((n_q, n_sc), dtype=np.float32)
        y_d64 = np.zeros((n_q, n_sc), dtype=np.float32)
        z_pool = np.zeros((n_q, 48), dtype=np.float64)

        b_lines = bank_meta["line"].astype(str).to_numpy()
        b_genes = bank_meta["target_gene"].astype(str).to_numpy()
        b_nc = bank_meta["n_cells"].to_numpy(dtype=np.float64)
        b_w = b_nc / (b_nc + 30.0)

        # Precompute per-line cluster weighted sums for O(1) leave-self-out subtraction!
        line_sum24: dict[str, np.ndarray] = {}
        line_w24: dict[str, np.ndarray] = {}
        line_sum64: dict[str, np.ndarray] = {}
        line_w64: dict[str, np.ndarray] = {}
        bank_row_lookup: dict[tuple[str, str], int] = {}
        for r_i, (ln, g) in enumerate(zip(b_lines, b_genes)):
            bank_row_lookup[(ln, g)] = r_i
        for ln in ALL_LINES:
            m = b_lines == ln
            if not np.any(m):
                continue
            wm = b_w[m]
            ym = bank_y500[m].astype(np.float64)
            q24_w = bank_q24[m] * wm[:, None]
            q64_w = bank_q64[m] * wm[:, None]
            line_sum24[ln] = q24_w.T @ ym  # [24, 500]
            line_w24[ln] = q24_w.sum(axis=0)  # [24]
            line_sum64[ln] = q64_w.T @ ym  # [64, 500]
            line_w64[ln] = q64_w.sum(axis=0)  # [64]

        for i, (tl, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
            t_ln, g_s = str(tl), str(g)
            s_entries = [(sr, float(nc), s_ln) for s_ln, (sr, nc) in bg_src.get(g_s, {}).items() if s_ln != t_ln]
            if not s_entries:
                q24 = dpmm24.weights_.copy()
                q64 = dpmm64.weights_.copy()
                js_div = 0.0
            else:
                ws = np.array(
                    [(nc / (nc + 30.0)) * (0.65 if s_ln in EXTRA_LINES else 1.0) for _, nc, s_ln in s_entries],
                    dtype=np.float64,
                )
                ws_n = ws / max(float(ws.sum()), 1e-12)
                s_rows_i = [sr for sr, _, _ in s_entries]
                z_pool[i] = ws_n @ z_src_all[s_rows_i]

                # Exact Bayes multi-source posterior fusion (tempered by 0.65 for well-calibrated uncertainty)
                avg_ll24 = ws_n @ ll24_src[s_rows_i]
                avg_ll64 = ws_n @ ll64_src[s_rows_i]
                q24 = _softmax_rows((log_pi24 + 0.65 * avg_ll24)[None, :])[0]
                q64 = _softmax_rows((log_pi64 + 0.65 * avg_ll64)[None, :])[0]

                # Source-to-source Jensen-Shannon divergence over K=24 pathways
                if len(s_rows_i) >= 2:
                    qs = _softmax_rows(log_pi24[None, :] + 0.65 * ll24_src[s_rows_i])
                    q_bar = ws_n @ qs
                    h_bar = -float(np.sum(q_bar * np.log(np.maximum(q_bar, 1e-12))))
                    h_each = -np.sum(qs * np.log(np.maximum(qs, 1e-12)), axis=1)
                    js_div = max(0.0, h_bar - float(ws_n @ h_each))
                else:
                    js_div = 0.0

            q24_q[i] = q24.astype(np.float32)
            q64_q[i] = q64.astype(np.float32)
            h24 = -float(np.sum(q24 * np.log(np.maximum(q24, 1e-12)))) / math.log(24.0)
            h64 = -float(np.sum(q64 * np.log(np.maximum(q64, 1e-12)))) / math.log(64.0)
            eff_k = (1.0 / max(float(np.sum(q24 * q24)), 1e-6)) / 24.0
            d_stats[i] = (h24, float(q24.max()), h64, float(q64.max()), float(js_div), float(eff_k))

            # Exact leave-self-out target-line DPMM posterior predictive mean
            if t_ln in line_sum24:
                s24 = line_sum24[t_ln].copy()
                w24 = line_w24[t_ln].copy()
                s64 = line_sum64[t_ln].copy()
                w64 = line_w64[t_ln].copy()
                self_r = bank_row_lookup.get((t_ln, g_s))
                if self_r is not None:
                    ws_self = b_w[self_r]
                    ys_self = bank_y500[self_r].astype(np.float64)
                    s24 -= (bank_q24[self_r] * ws_self)[:, None] * ys_self[None, :]
                    w24 -= bank_q24[self_r] * ws_self
                    s64 -= (bank_q64[self_r] * ws_self)[:, None] * ys_self[None, :]
                    w64 -= bank_q64[self_r] * ws_self
                mu24 = s24 / np.maximum(w24[:, None] + 1.5, 1e-6)
                mu64 = s64 / np.maximum(w64[:, None] + 1.5, 1e-6)
                p24 = q24 @ mu24
                p64 = q64 @ mu64
                p24c = p24 - p24.mean()
                p64c = p64 - p64.mean()
                y_d24[i] = (p24c / max(float(np.std(p24c)), 1e-8)).astype(np.float32)
                y_d64[i] = (p64c / max(float(np.std(p64c)), 1e-8)).astype(np.float32)

        return {
            "q24": q24_q, "q64": q64_q, "d_stats": d_stats,
            "y_d24": y_d24, "y_d64": y_d64, "z_pool": z_pool,
        }

    # Note: for test_df, bank is full training data; for train/val, bank is fold-training data (zero leakage!)
    out_tr = _infer_split(meta_use, by_gene_tr, ll24_tr, ll64_tr, z_tr_all, meta_tr, y500_tr_z, q24_bank_tr, q64_bank_tr)
    out_va = _infer_split(meta_va, by_gene_tr, ll24_tr, ll64_tr, z_tr_all, meta_tr, y500_tr_z, q24_bank_tr, q64_bank_tr)
    # For test_df, fit a full-data reference ONLY using fold's DPMM parameters (strict fold ensemble parity!)
    out_te = _infer_split(
        test_df, by_gene_full, ll24_full, ll64_full, z_full_all,
        meta_tr, y500_tr_z, q24_bank_tr, q64_bank_tr,
    )

    # 3. Closed-Form Dirichlet-Regime-Conditioned Bayesian Shrinkage Ridge (exact LOO on train!)
    y_dr_tr = np.zeros((len(meta_use), n_sc), dtype=np.float32)
    y_dr_va = np.zeros((len(meta_va), n_sc), dtype=np.float32)
    y_dr_te = np.zeros((len(test_df), n_sc), dtype=np.float32)

    # Build standardized target y for meta_use rows
    use_map = {(str(ln), str(g)): ri for ri, (ln, g) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"]))}
    y_use = np.zeros((len(meta_use), n_sc), dtype=np.float64)
    for i, (ln, g) in enumerate(zip(meta_use["line"], meta_use["target_gene"])):
        ri = use_map[(str(ln), str(g))]
        yr = x_tr_raw[ri, scored_col_idx].astype(np.float64)
        m = ~np.isnan(yr)
        gi = sg2i.get(str(g))
        if gi is not None:
            m[gi] = False
        if m.sum() >= 2:
            v = yr[m]
            vc = v - v.mean()
            sd = float(np.sqrt(np.mean(vc * vc)))
            if sd > 1e-8:
                y_use[i, m] = vc / sd

    w_use_base = meta_use["n_cells"].to_numpy(dtype=np.float64)
    w_use_base = w_use_base / (w_use_base + 30.0)

    for t_ln in ALL_LINES:
        tr_idx = np.where(meta_use["line"].to_numpy() == t_ln)[0]
        va_idx = np.where(meta_va["line"].to_numpy() == t_ln)[0]
        te_idx = np.where(test_df["line"].to_numpy() == t_ln)[0]
        if len(tr_idx) < 40:
            continue

        x_t = np.hstack([out_tr["z_pool"][tr_idx], np.ones((len(tr_idx), 1), dtype=np.float64)])
        y_t = y_use[tr_idx]
        w_t = w_use_base[tr_idx]
        q_t = out_tr["q24"][tr_idx].astype(np.float64)

        # Global MAP Ridge on target line (with LOO)
        w_glob, loo_glob, _ = _weighted_ridge_and_loo(x_t, y_t, w_t, lam=45.0)
        res_t = y_t - loo_glob  # Out-of-sample residual to explain per Dirichlet regime!

        pred_tr_mix = loo_glob.copy()
        x_va_t = np.hstack([out_va["z_pool"][va_idx], np.ones((len(va_idx), 1), dtype=np.float64)]) if len(va_idx) else None
        x_te_t = np.hstack([out_te["z_pool"][te_idx], np.ones((len(te_idx), 1), dtype=np.float64)]) if len(te_idx) else None
        pred_va_mix = (x_va_t @ w_glob) if x_va_t is not None else None
        pred_te_mix = (x_te_t @ w_glob) if x_te_t is not None else None

        # Per-regime MAP shrinkage delta Ridge (strong prior precision lam_k = 120.0 -> zero overfit!)
        for k in range(24):
            wk = w_t * q_t[:, k]
            if float(wk.sum()) < 8.0:
                continue
            dw_k, loo_dw_k, _ = _weighted_ridge_and_loo(x_t, res_t, wk, lam=120.0)
            pred_tr_mix += q_t[:, k : k + 1] * loo_dw_k
            if pred_va_mix is not None and x_va_t is not None:
                pred_va_mix += out_va["q24"][va_idx, k : k + 1].astype(np.float64) * (x_va_t @ dw_k)
            if pred_te_mix is not None and x_te_t is not None:
                pred_te_mix += out_te["q24"][te_idx, k : k + 1].astype(np.float64) * (x_te_t @ dw_k)

        y_dr_tr[tr_idx] = row_zscore_np(pred_tr_mix).astype(np.float32)
        if pred_va_mix is not None:
            y_dr_va[va_idx] = row_zscore_np(pred_va_mix).astype(np.float32)
        if pred_te_mix is not None:
            y_dr_te[te_idx] = row_zscore_np(pred_te_mix).astype(np.float32)

    out_tr["y_dir_ridge"] = y_dr_tr
    out_va["y_dir_ridge"] = y_dr_va
    out_te["y_dir_ridge"] = y_dr_te
    return {"tr": out_tr, "va": out_va, "te": out_te}


def build_complex_and_twin_retrieval(
    mdf: pd.DataFrame,
    by_gene_src: dict[str, dict[str, tuple[int, float]]],
    x_orth_src: np.ndarray,
    bank_meta: pd.DataFrame,
    y500_bank_z: np.ndarray,
    x_orth_bank: np.ndarray,
    by_gene_bank: dict[str, dict[str, tuple[int, float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_q = len(mdf)
    n_sc = y500_bank_z.shape[1]
    y_cpx = np.zeros((n_q, n_sc), dtype=np.float32)
    y_tw = np.zeros((n_q, n_sc), dtype=np.float32)
    ret_stats = np.zeros((n_q, 6), dtype=np.float32)

    b_lines = bank_meta["line"].astype(str).to_numpy()
    b_genes = bank_meta["target_gene"].astype(str).to_numpy()
    b_syms = bank_meta["target_symbol"].astype(str).to_numpy()
    b_nc = bank_meta["n_cells"].to_numpy(dtype=np.float64)
    b_keys = [extract_symbol_keys(s) for s in b_syms]
    b_kf = np.array([k[0] for k in b_keys])
    b_kr = np.array([k[1] for k in b_keys])
    b_kc = np.array([k[2] for k in b_keys])

    bank_orth_by_line: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ln in ALL_LINES:
        rows = np.where(b_lines == ln)[0]
        if len(rows) == 0:
            continue
        ob = np.zeros((len(rows), x_orth_bank.shape[1]), dtype=np.float32)
        for j, ri in enumerate(rows):
            g_s = b_genes[ri]
            acc = np.zeros(x_orth_bank.shape[1], dtype=np.float64)
            ws = 0.0
            for s_ln, (sr, s_nc) in by_gene_bank.get(g_s, {}).items():
                if s_ln == ln:
                    continue
                sw = float(s_nc) / (float(s_nc) + 30.0)
                acc += sw * x_orth_bank[sr]
                ws += sw
            if ws > 0:
                nrm = float(np.linalg.norm(acc))
                if nrm > 1e-8:
                    ob[j] = (acc / nrm).astype(np.float32)
            else:
                ob[j] = x_orth_bank[ri]
        bank_orth_by_line[ln] = (
            rows, b_genes[rows], b_nc[rows] / (b_nc[rows] + 30.0),
            ob, b_kf[rows], b_kr[rows], b_kc[rows],
        )

    for i, (tl, g, sym) in enumerate(zip(mdf["line"], mdf["target_gene"], mdf["target_symbol"])):
        t_ln, g_str = str(tl), str(g)
        if t_ln not in bank_orth_by_line:
            continue
        b_rows, b_g, b_w, b_ob, bk_f, bk_r, bk_c = bank_orth_by_line[t_ln]
        not_self = b_g != g_str

        q_orth = np.zeros(x_orth_src.shape[1], dtype=np.float64)
        for s_ln, (sr, s_nc) in by_gene_src.get(g_str, {}).items():
            if s_ln == t_ln:
                continue
            sw = float(s_nc) / (float(s_nc) + 30.0)
            q_orth += sw * x_orth_src[sr]
        qn = float(np.linalg.norm(q_orth))
        q_u = (q_orth / qn).astype(np.float32) if qn > 1e-8 else None
        osims = (b_ob @ q_u).astype(np.float64) if q_u is not None else np.zeros(len(b_rows), dtype=np.float64)
        osims[~not_self] = -2.0

        qf, qr, qc = extract_symbol_keys(str(sym))
        sib_w = np.zeros(len(b_rows), dtype=np.float64)
        if qf:
            sib_w += 3.0 * (bk_f == qf)
        if qr:
            sib_w += 2.0 * (bk_r == qr)
        if qc:
            sib_w += 1.0 * (bk_c == qc)
        sib_w[~not_self] = 0.0
        has_sib = sib_w > 0
        if np.any(has_sib):
            idx_s = np.where(has_sib)[0]
            s_gate = np.maximum(osims[idx_s] + 0.15, 0.05)
            wt = sib_w[idx_s] * b_w[idx_s] * s_gate
            if float(wt.sum()) > 1e-12:
                wt /= float(wt.sum())
                vc = wt @ y500_bank_z[b_rows[idx_s]]
                vcc = vc - float(vc.mean())
                y_cpx[i] = (vcc / max(float(np.std(vcc)), 1e-8)).astype(np.float32)
                ret_stats[i, 0] = 1.0
                ret_stats[i, 1] = math.log1p(float(len(idx_s))) / 4.0
                ret_stats[i, 2] = float(np.sum(wt * np.maximum(osims[idx_s], 0.0)))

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

    return y_cpx, y_tw, ret_stats


def apply_line_subset_dropout(src_mask: torch.Tensor, p_row: float = 0.55, p_drop: float = 0.35) -> torch.Tensor:
    out = src_mask.clone()
    k = out.sum(dim=1)
    can = (k >= 2.0) & (torch.rand(len(out), device=out.device) < p_row)
    if not torch.any(can):
        return out
    keep = (torch.rand_like(out) >= p_drop).to(out.dtype)
    cand = out * keep
    ok = cand.sum(dim=1) >= 1.0
    use = can & ok
    out[use] = cand[use]
    return out


class DirichletPathwayMixtureNet(nn.Module):
    """Reparameterized Variational Dirichlet-Latent & Dirichlet-Mixture Network."""

    def __init__(
        self,
        tok_dim: int,
        tg_dim: int,
        cond_dim: int,
        n_scored: int = 500,
        n_pathways: int = 32,
        d_model: int = 256,
        n_heads: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_scored = n_scored
        self.n_pathways = n_pathways

        self.src_proj = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.src_line_emb = nn.Parameter(torch.randn(1, 6, d_model) * 0.02)
        self.q_proj = nn.Sequential(
            nn.Linear(tg_dim + cond_dim + 24 + 64 + 6 + 6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.src_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            ),
            num_layers=2,
        )

        self.ctx_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + cond_dim + 24 + 64 + 6 + 6, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )

        # Per-source Ridge gating
        self.ridge_gate = nn.Linear(384, 6)

        # Variational Dirichlet #1: Mixture over 6 orthogonal Bayesian/Generative anchors
        # [y_ridge, y_dir_ridge, y_dpmm24, y_dpmm64, y_cpx, y_tw]
        self.alpha_mix_head = nn.Sequential(
            nn.Linear(384 + 6 + 6, 128),
            nn.GELU(),
            nn.Linear(128, 6),
        )

        # Variational Dirichlet #2: Latent biological pathway simplex pi ~ Dir(alpha_path(x))
        self.alpha_path_head = nn.Sequential(
            nn.Linear(384 + 24 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_pathways),
        )
        # Learnable shared + line-specific pathway basis dictionaries [6, K_path, 500]
        self.path_basis_shared = nn.Parameter(torch.randn(n_pathways, n_scored) * 0.04)
        self.path_basis_line = nn.Parameter(torch.randn(6, n_pathways, n_scored) * 0.02)
        self.path_scale = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))

        # Direct fine residual + Aux SVD head + bounded 1D sqrt(500) u_lm head
        self.res_head = nn.Sequential(
            nn.Linear(384 + n_scored, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_scored),
        )
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        self.aux_head = nn.Linear(384, 256)
        self.ulm_head = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.ulm_head[-1].weight)
        nn.init.zeros_(self.ulm_head[-1].bias)

    def forward(
        self,
        src_tok: torch.Tensor,
        src_mask: torch.Tensor,
        src_w: torch.Tensor,
        src_ridge: torch.Tensor,
        y_dir_ridge: torch.Tensor,
        y_d24: torch.Tensor,
        y_d64: torch.Tensor,
        y_cpx: torch.Tensor,
        y_tw: torch.Tensor,
        q24: torch.Tensor,
        q64: torch.Tensor,
        d_stats: torch.Tensor,
        ret_stats: torch.Tensor,
        tg_feat: torch.Tensor,
        base_cond: torch.Tensor,
        line_idx: torch.Tensor,
        u_lm: torch.Tensor,
        n_mc: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = src_tok.size(0)
        pad_src = src_mask < 0.5

        h_src = self.src_proj(src_tok) + self.src_line_emb
        h_q = self.q_proj(torch.cat([tg_feat, base_cond, q24, q64, d_stats, ret_stats], dim=-1)).unsqueeze(1)
        seq = torch.cat([h_src, h_q], dim=1)
        kpm = torch.cat([pad_src, torch.zeros((bsz, 1), dtype=torch.bool, device=src_tok.device)], dim=1)
        seq = self.src_enc(seq, src_key_padding_mask=kpm)
        we = src_w * src_mask
        wn = we / we.sum(dim=1, keepdim=True).clamp(min=1e-6)
        h_pool = (wn.unsqueeze(-1) * seq[:, :6, :]).sum(dim=1)
        h_q_out = seq[:, 6, :]

        ctx = self.ctx_fuse(torch.cat([h_q_out, h_pool, base_cond, q24, q64, d_stats, ret_stats], dim=-1))

        # Per-source Ridge anchor
        lr = (self.ridge_gate(ctx) + torch.log(src_w.clamp(min=1e-4))).masked_fill(pad_src, -1e4)
        wr = torch.softmax(lr, dim=-1) * src_mask
        wr = wr / wr.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        y_ridge = row_zscore_torch((wr.unsqueeze(-1) * src_ridge).sum(dim=1))

        anchors = torch.stack([y_ridge, y_dir_ridge, y_d24, y_d64, y_cpx, y_tw], dim=1)  # [B, 6, 500]
        # Variational Dirichlet concentration parameters (> 0.5 for stable gradients)
        alpha_mix = 0.5 + F.softplus(self.alpha_mix_head(torch.cat([ctx, d_stats, ret_stats], dim=-1)))
        alpha_path = 0.5 + F.softplus(self.alpha_path_head(torch.cat([ctx, q24, q64], dim=-1)))

        dist_mix = Dirichlet(alpha_mix)
        dist_path = Dirichlet(alpha_path)

        basis = self.path_basis_shared.unsqueeze(0) + self.path_basis_line[line_idx]  # [B, K_p, 500]
        p_scale = F.softplus(self.path_scale(ctx))  # [B, 1]
        g_ulm = 0.25 * torch.tanh(self.ulm_head(ctx)) * math.sqrt(500.0)

        if self.training:
            w_m = dist_mix.rsample()  # [B, 6]
            pi_p = dist_path.rsample()  # [B, K_p]
            y_mix = (w_m.unsqueeze(-1) * anchors).sum(dim=1)
            y_path = torch.bmm(pi_p.unsqueeze(1), basis).squeeze(1)
            y_out = y_mix + p_scale * y_path + self.res_head(torch.cat([ctx, row_zscore_torch(y_mix)], dim=-1)) + g_ulm * u_lm
        else:
            # Monte Carlo Dirichlet Posterior Predictive Averaging!
            y_acc = torch.zeros((bsz, self.n_scored), dtype=ctx.dtype, device=ctx.device)
            for _ in range(max(n_mc, 1)):
                w_m = dist_mix.sample() if n_mc > 1 else dist_mix.mean
                pi_p = dist_path.sample() if n_mc > 1 else dist_path.mean
                y_mix = (w_m.unsqueeze(-1) * anchors).sum(dim=1)
                y_path = torch.bmm(pi_p.unsqueeze(1), basis).squeeze(1)
                y_s = y_mix + p_scale * y_path + self.res_head(torch.cat([ctx, row_zscore_torch(y_mix)], dim=-1)) + g_ulm * u_lm
                y_acc = y_acc + row_zscore_torch(y_s)
            y_out = y_acc / float(max(n_mc, 1))

        # Exact analytical KL(Dir(alpha) || Dir(prior))
        prior_mix = Dirichlet(torch.full_like(alpha_mix, 1.2))
        prior_path = Dirichlet(torch.full_like(alpha_path, 0.8))
        kl_tot = kl_divergence(dist_mix, prior_mix) + 0.5 * kl_divergence(dist_path, prior_path)
        return y_out, self.aux_head(ctx), kl_tot, alpha_mix


def dirichlet_variational_loss(
    y_out: torch.Tensor,
    aux_pred: torch.Tensor,
    kl_tot: torch.Tensor,
    y_norm: torch.Tensor,
    y_mask: torch.Tensor,
    y_aux: torch.Tensor,
    weights: torch.Tensor,
    beta_kl: float = 0.0015,
) -> torch.Tensor:
    cnt = y_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (y_out * y_mask).sum(dim=1, keepdim=True) / cnt
    pc = (y_out - pm) * y_mask
    p_z = pc / torch.sqrt((pc * pc).sum(dim=1, keepdim=True) / cnt + 1e-8)
    r = (p_z * y_norm * y_mask).sum(dim=1) / cnt.squeeze(1)
    l_pear = 1.0 - r
    l_hub = (F.huber_loss(p_z, y_norm, reduction="none", delta=1.0) * y_mask).sum(dim=1) / cnt.squeeze(1)
    l_aux = ((aux_pred - y_aux) ** 2).mean(dim=1)
    row_loss = 0.65 * l_pear + 0.25 * l_hub + 0.10 * l_aux + beta_kl * kl_tot
    return (row_loss * weights).sum() / weights.sum().clamp(min=1e-6)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Step 48: Variational Dirichlet-Process Pathway Mixture | device={device} ===", flush=True)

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
    ckpt_dir = out_dir / "ckpt_step48_dirichlet_mixture"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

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
        dpmm_pack = fit_and_infer_dpmm_and_dir_ridge(
            meta_tr, meta_use, meta_va, test_df, x_tr,
            x_orth_tr, x_orth_full, y500_tr_z, y500_full_z,
            by_gene_tr, by_gene_full, scored_col_idx, scored_genes,
        )
        ycpx_tr, ytw_tr, rstat_tr = build_complex_and_twin_retrieval(
            meta_use, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr,
        )
        ycpx_va, ytw_va, rstat_va = build_complex_and_twin_retrieval(
            meta_va, by_gene_tr, x_orth_tr, meta_tr, y500_tr_z, x_orth_tr, by_gene_tr,
        )
        ycpx_te, ytw_te, rstat_te = build_complex_and_twin_retrieval(
            test_df, by_gene_full, x_orth_full, meta_df, y500_full_z, x_orth_full, by_gene_full,
        )

        # Quick diagnostic print of closed-form generative DPMM + DirRidge on val fold
        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        tg_va = meta_va["target_gene"].tolist()
        if fold_id == 0:
            sc_d24, _ = score_pearson(y_va_true, dpmm_pack["va"]["y_d24"], tg_va, scored_genes)
            sc_d64, _ = score_pearson(y_va_true, dpmm_pack["va"]["y_d64"], tg_va, scored_genes)
            sc_dr, _ = score_pearson(y_va_true, dpmm_pack["va"]["y_dir_ridge"], tg_va, scored_genes)
            print(f"  Fold 00 Generative Anchors: DPMM24={sc_d24:.5f} | DPMM64={sc_d64:.5f} | DirRidge={sc_dr:.5f}", flush=True)

        x_mean_tr = np.zeros(n_genes, dtype=np.float64)
        for ln, rows in line_rows.items():
            if rows:
                x_mean_tr += (x_imp_tr[rows] / line_rms_tr[ln]).sum(axis=0)
        x_mean_tr /= float(len(meta_tr))

        def build_pack_dir(mdf, bg, x_imp_m, lrms):
            n_r = len(mdf)
            src_tok = np.zeros((n_r, 6, 101), dtype=np.float32)
            src_mask = np.zeros((n_r, 6), dtype=np.float32)
            src_w = np.zeros((n_r, 6), dtype=np.float32)
            tg_f = np.zeros((n_r, tg_emb.shape[1]), dtype=np.float32)
            line_oh = np.zeros((n_r, 6), dtype=np.float32)
            line_idx_a = np.zeros(n_r, dtype=np.int64)
            base_f = np.zeros((n_r, 5), dtype=np.float32)
            eda_f = np.zeros((n_r, 5), dtype=np.float32)
            u_lm = np.zeros((n_r, n_sc), dtype=np.float32)

            for i, (tl, g) in enumerate(zip(mdf["line"], mdf["target_gene"])):
                t_ln, sg_i = str(tl), str(g)
                li = a2i[t_ln]
                line_oh[i, li] = 1.0
                line_idx_a[i] = li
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
                "tg_feat": tg_f, "base_cond": cond, "line_idx": line_idx_a, "u_lm": u_lm,
            }

        pk_tr = build_pack_dir(meta_use, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_va = build_pack_dir(meta_va, by_gene_tr, x_imp_tr, line_rms_tr)
        pk_te = build_pack_dir(test_df, by_gene_full, x_imp_full, line_rms_full)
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
        t_lidx = torch.from_numpy(pk_tr["line_idx"]).to(device)
        t_ulm = torch.from_numpy(pk_tr["u_lm"]).to(device)
        t_ydr = torch.from_numpy(dpmm_pack["tr"]["y_dir_ridge"]).to(device)
        t_yd24 = torch.from_numpy(dpmm_pack["tr"]["y_d24"]).to(device)
        t_yd64 = torch.from_numpy(dpmm_pack["tr"]["y_d64"]).to(device)
        t_q24 = torch.from_numpy(dpmm_pack["tr"]["q24"]).to(device)
        t_q64 = torch.from_numpy(dpmm_pack["tr"]["q64"]).to(device)
        t_dst = torch.from_numpy(dpmm_pack["tr"]["d_stats"]).to(device)
        t_rstat = torch.from_numpy(rstat_tr).to(device)
        t_ycpx = torch.from_numpy(ycpx_tr).to(device)
        t_ytw = torch.from_numpy(ytw_tr).to(device)
        t_yn = torch.from_numpy(y_tr_norm).to(device)
        t_ym = torch.from_numpy(y_mask_tr.astype(np.float32)).to(device)
        t_ya = torch.from_numpy(y_aux_tr).to(device)
        t_w = torch.from_numpy(w_tr).to(device)

        @torch.no_grad()
        def _predict_jk(net, pk, r_arr, dp, ycpx_a, ytw_a, rstat_a, n_mc: int = 16):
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
                        torch.from_numpy(dp["y_dir_ridge"][sub]).to(device),
                        torch.from_numpy(dp["y_d24"][sub]).to(device),
                        torch.from_numpy(dp["y_d64"][sub]).to(device),
                        torch.from_numpy(ycpx_a[sub]).to(device),
                        torch.from_numpy(ytw_a[sub]).to(device),
                        torch.from_numpy(dp["q24"][sub]).to(device),
                        torch.from_numpy(dp["q64"][sub]).to(device),
                        torch.from_numpy(dp["d_stats"][sub]).to(device),
                        torch.from_numpy(rstat_a[sub]).to(device),
                        torch.from_numpy(pk["tg_feat"][sub]).to(device),
                        torch.from_numpy(pk["base_cond"][sub]).to(device),
                        torch.from_numpy(pk["line_idx"][sub]).to(device),
                        torch.from_numpy(pk["u_lm"][sub]).to(device),
                        n_mc=n_mc,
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
            seed_c = 48000 + fold_id * 71 + s_i * 173
            torch.manual_seed(seed_c)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_c)
            np.random.seed(seed_c)

            model = DirichletPathwayMixtureNet(
                tok_dim=101, tg_dim=tg_emb.shape[1], cond_dim=pk_tr["base_cond"].shape[-1],
                n_scored=n_sc, n_pathways=32, d_model=256, n_heads=8, dropout=0.15,
            ).to(device)
            if fold_id == 0 and s_i == 0:
                print(f"DirichletPathwayMixtureNet params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

            swa_m = copy.deepcopy(model)
            swa_n = 0
            opt = torch.optim.AdamW(model.parameters(), lr=1.1e-3, weight_decay=0.05)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1.2e-4)

            for ep in range(n_epochs):
                model.train()
                perm = torch.randperm(n_use, device=device)
                # Linear KL warm-up over first 20 epochs
                b_kl = 0.0015 * min(1.0, float(ep + 1) / 20.0)
                for st in range(0, n_use, batch_size):
                    idx = perm[st : st + batch_size]
                    sm = apply_line_subset_dropout(t_smask[idx], p_row=0.55, p_drop=0.35)
                    sw = t_sw[idx]
                    stok = t_stok[idx] + 0.06 * torch.randn_like(t_stok[idx]) * sm.unsqueeze(-1)
                    # Anchor dropout so Variational Dirichlet mixture never collapses onto 1 anchor
                    kd24 = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_yd24.dtype)
                    kd64 = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_yd64.dtype)
                    kdr = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ydr.dtype)
                    kc = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ycpx.dtype)
                    kt = (torch.rand((len(idx), 1), device=device) >= 0.20).to(t_ytw.dtype)

                    opt.zero_grad(set_to_none=True)
                    y_o, a_p, kl_t, _ = model(
                        stok, sm, sw, t_sridge[idx],
                        t_ydr[idx] * kdr, t_yd24[idx] * kd24, t_yd64[idx] * kd64,
                        t_ycpx[idx] * kc, t_ytw[idx] * kt,
                        t_q24[idx], t_q64[idx], t_dst[idx], t_rstat[idx],
                        t_tgf[idx], t_cond[idx], t_lidx[idx], t_ulm[idx],
                    )
                    loss = dirichlet_variational_loss(
                        y_o, a_p, kl_t, t_yn[idx], t_ym[idx], t_ya[idx], t_w[idx], beta_kl=b_kl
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

            pf, pt = _predict_jk(swa_m, pk_va, ridge_va, dpmm_pack["va"], ycpx_va, ytw_va, rstat_va, n_mc=16)
            _, pte = _predict_jk(swa_m, pk_te, ridge_te, dpmm_pack["te"], ycpx_te, ytw_te, rstat_te, n_mc=16)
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
        print(f"Fold {fold_id:02d} ({time.time() - tf:5.1f}s): full={sc_f:.5f} | {n_seeds}-seed DirMix+MC16+TTA={sc_t:.5f} | {pl_f}", flush=True)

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

    print(f"\n=== Step 48 Variational Dirichlet-Process Mixture Complete ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"OOF Mean Pearson ({n_splits * n_seeds} DirMix nets + MC16 + TTA): {sc_all:.5f} | {per_line}", flush=True)

    np.savez_compressed(
        out_dir / "step48_gpu_dirichlet_pathway_mixture_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_all.astype(np.float32), pred_var=var_all.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_dirichlet_pathway_mixture.json").write_text(
        json.dumps({"step48_dirichlet_pathway_mixture": {"mean_pearson": sc_all, "per_line": per_line}}, indent=2)
    )
    te_final = row_zscore_np(te_accum)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_path = out_dir / "SUB-092_step48_gpu_dirichlet_pathway_mixture.csv"
    sub_df.to_csv(sub_path, index=False)
    print(f"Saved {sub_path} ({sub_df.shape})", flush=True)


if __name__ == "__main__":
    main()

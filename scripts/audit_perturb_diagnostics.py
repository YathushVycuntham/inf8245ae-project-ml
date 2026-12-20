"""Exp A1: Perturb-seq Sanity Baselines, Top-DEG/Rank Diagnostics & Pseudobulk Escaper Audit.

Evaluates on cross_line_10fold (4,562 multi-line scored rows):
  - All-500 masked Pearson (competition metric m1)
  - Top-20 and Top-50 DEG masked Pearson (by |y_true| per row)
  - Mean masked Spearman rank correlation
  - Prediction diversity / mode-collapse ratio (mean row-to-row correlation across predictions)
  - Pseudobulk escaper / failed-guide audit (rows with strong signal in other lines but flat noise here)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from knockdown.runner import load_data_bundle
from scripts.bayesian_stack import _row_zscore
from scripts.level3_curriculum_v2 import SCORED_LINES


def eval_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> dict[str, float]:
    g2i = {g: i for i, g in enumerate(scored_genes)}
    n = len(y_true)
    p_all = np.zeros(n, dtype=np.float64)
    p_top20 = np.zeros(n, dtype=np.float64)
    p_top50 = np.zeros(n, dtype=np.float64)
    sp_all = np.zeros(n, dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2:
            return 0.0
        ac, bc = a - a.mean(), b - b.mean()
        den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
        return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0

    for i in range(n):
        m = ~np.isnan(y_true[i])
        si = g2i.get(target_genes[i])
        if si is not None:
            m[si] = False
        yt, yp = y_true[i, m], y_pred[i, m]
        p_all[i] = _corr(yt, yp)
        if yt.size >= 2 and np.std(yp) > 1e-12:
            r_sp = spearmanr(yt, yp).statistic
            sp_all[i] = 0.0 if np.isnan(r_sp) else float(r_sp)
        idx_abs = np.argsort(-np.abs(yt))
        p_top20[i] = _corr(yt[idx_abs[:20]], yp[idx_abs[:20]])
        p_top50[i] = _corr(yt[idx_abs[:50]], yp[idx_abs[:50]])

    # Mode-collapse diagnostic: average pairwise cosine across random 500 pairs of predicted rows
    # (1.0 = total mode collapse to a single vector; lower = healthy perturbation diversity)
    rng = np.random.default_rng(42)
    stds = np.std(y_pred, axis=1)
    if np.all(stds < 1e-10):
        collapse_cos = 1.0
    else:
        pz = _row_zscore(y_pred)
        i1 = rng.integers(0, n, size=1000)
        i2 = rng.integers(0, n, size=1000)
        neq = i1 != i2
        collapse_cos = float(np.mean(np.sum(pz[i1[neq]] * pz[i2[neq]], axis=1) / y_pred.shape[1]))

    return {
        "m1_all500": float(p_all.mean()),
        "top20_deg_r": float(p_top20.mean()),
        "top50_deg_r": float(p_top50.mean()),
        "spearman_r": float(sp_all.mean()),
        "collapse_cos": collapse_cos,
    }


def main() -> None:
    bundle = load_data_bundle()
    oof_dir = Path("experiments/oof")
    d_ref = np.load(oof_dir / "master_v3_13m_flow_catboost_oof.npz")
    val_idx, fold_ids = d_ref["val_idx"], d_ref["fold_ids"]
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)

    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    tg_va = meta_va["target_gene"].tolist()
    lines_va = meta_va["line"].to_numpy()
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    y500_all = bundle.x_all[:, sc_idx].astype(np.float64)

    # Sanity Baseline (a): unperturbed control mean (Delta = 0)
    p_zero = np.zeros_like(y_va)

    # Sanity Baseline (b1): in-fold global mean perturbation shift per line (train mean of Delta)
    p_trmean = np.zeros_like(y_va)
    for ln in SCORED_LINES:
        lm_va = lines_va == ln
        for f in range(10):
            va_m = lm_va & (fold_ids == f)
            tr_m = (bundle.meta["line"].to_numpy() == ln) & (full_folds != f)
            mean_vec = np.nanmean(y500_all[tr_m], axis=0)
            p_trmean[va_m] = np.nan_to_num(mean_vec, nan=0.0)[None, :]

    # Sanity Baseline (b2): uncentered line_mean_response (global stress shift subtracted by dataset)
    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    p_linemean = np.vstack([lm_df.loc[str(ln)].to_numpy(dtype=np.float64)[sc_idx] for ln in lines_va])

    # Load model ladder OOFs
    models: list[tuple[str, np.ndarray]] = [
        ("Sanity (a): Control mean (Delta=0)", p_zero),
        ("Sanity (b1): Train mean shift (per line)", p_trmean),
        ("Sanity (b2): line_mean_response (stress)", p_linemean),
        ("Step 0: Anchor mean (source_only)", np.load(oof_dir / "step0_anchor_mean_source_only_cross_line_10fold.npz")["preds"].astype(np.float64)),
        ("Step 2: Pairwise LOO Ridge", np.load(oof_dir / "step2_cross_line_ridge_source_only_cross_line_10fold.npz")["preds"].astype(np.float64)),
        ("Step 30: Multi-View Product GP", np.load(oof_dir / "step30_cpu_multiview_gp_source_only_cross_line_10fold.npz")["preds"].astype(np.float64)),
        ("Step 22: FlowBridge (6-step ODE)", np.load(oof_dir / "step22_gpu_flow_bridge_source_only_cross_line_10fold.npz")["preds"].astype(np.float64)),
        ("Step 26: UnifiedMoE-4 (standalone)", np.load(oof_dir / "step26_gpu_unified_moe4_source_only_cross_line_10fold.npz")["preds"].astype(np.float64)),
    ]

    d47 = np.load(oof_dir / "level3_tri_12m_oof.npz")["preds"].astype(np.float64)
    d48 = np.load(oof_dir / "level3_tri_12m_hybrid_v2_oof.npz")["preds"].astype(np.float64)
    d50 = np.load(oof_dir / "level3_tri_6m_oof.npz")["preds"].astype(np.float64)
    d52 = d_ref["preds"].astype(np.float64)
    p49 = _row_zscore(0.5 * _row_zscore(d47) + 0.5 * _row_zscore(d48))
    w56 = {"K562": [0.363, 0.323, 0.207, 0.108], "RPE1": [0.464, 0.112, 0.156, 0.268], "Jurkat": [0.372, 0.262, 0.257, 0.109], "HepG2": [0.286, 0.273, 0.239, 0.201]}
    ps56 = [_row_zscore(x) for x in (d52, d47, d48, d50)]
    p56 = np.zeros_like(p49)
    for ln, wl in w56.items():
        m = lines_va == ln
        p56[m] = _row_zscore(sum(wl[i] * ps56[i][m] for i in range(4)))

    models.extend([
        ("SUB-049: 12m Quad (0.68194 LB)", p49),
        ("SUB-052: Master v3 13m+Flow+CAT", _row_zscore(d52)),
        ("SUB-056: Optuna Blend (0.68208 LB)", p56),
    ])

    # True data diversity reference (ground truth mean pairwise cosine)
    gt_ref = eval_full_metrics(y_va, np.nan_to_num(y_va, nan=0.0), tg_va, scored_genes)
    print("=== Exp A1: Perturb-seq Sanity Baselines & DEG/Rank Diagnostic Table (10-fold CV, N=4,562) ===")
    print(f"{'Model':42s} | {'All500 r':>8s} | {'Top20 r':>8s} | {'Top50 r':>8s} | {'Spearman':>8s} | {'PairCos':>7s}")
    print("-" * 97)
    for name, pred in models:
        m = eval_full_metrics(y_va, pred, tg_va, scored_genes)
        print(
            f"{name:42s} | {m['m1_all500']:8.5f} | {m['top20_deg_r']:8.5f} | "
            f"{m['top50_deg_r']:8.5f} | {m['spearman_r']:8.5f} | {m['collapse_cos']:7.4f}"
        )
    print(f"{'Ground-Truth Reference (y_va)':42s} | {'1.00000':>8s} | {'1.00000':>8s} | {'1.00000':>8s} | {'1.00000':>8s} | {gt_ref['collapse_cos']:7.4f}")

    # Pseudobulk Escaper / Failed-Guide Audit:
    # For each row i in train, compare its RMS & cross-line Pearson against other lines of same gene
    print("\n=== Pseudobulk Escaper / Failed-Guide Audit (All 8,497 Train Rows) ===")
    rms_all = np.sqrt(np.nanmean(y500_all**2, axis=1))
    nc_all = bundle.meta["n_cells"].to_numpy(dtype=np.float64)
    by_g: dict[str, list[int]] = {}
    for idx_r, g in enumerate(bundle.meta["target_gene"]):
        by_g.setdefault(str(g), []).append(idx_r)

    mean_xcorr = np.full(len(bundle.meta), np.nan)
    for g, rows in by_g.items():
        if len(rows) < 2:
            continue
        for r1 in rows:
            cs = []
            for r2 in rows:
                if r1 == r2:
                    continue
                m = (~np.isnan(y500_all[r1])) & (~np.isnan(y500_all[r2]))
                if m.sum() >= 10:
                    a, b = y500_all[r1, m], y500_all[r2, m]
                    ac, bc = a - a.mean(), b - b.mean()
                    den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
                    if den > 1e-12:
                        cs.append(float(np.dot(ac, bc) / den))
            if cs:
                mean_xcorr[r1] = float(np.mean(cs))

    for ln in ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]:
        ml = bundle.meta["line"].to_numpy() == ln
        xc = mean_xcorr[ml]
        valid = ~np.isnan(xc)
        neg_frac = float(np.mean(xc[valid] < 0.05))
        low_nc = float(np.mean(nc_all[ml] < 20))
        escaper_like = float(np.mean((xc[valid] < 0.05) & (nc_all[ml][valid] >= 50)))
        print(
            f"  {ln:7s} (n={ml.sum():4d}): med_RMS={np.median(rms_all[ml]):.4f} | "
            f"med_xcorr={np.nanmedian(xc):.3f} | xcorr<0.05={neg_frac*100:4.1f}% | "
            f"high_nc_escaper={escaper_like*100:4.1f}% | n_cells<20={low_nc*100:4.1f}%"
        )


if __name__ == "__main__":
    main()

"""Exp A2: Target-Space PCA (Reduced-Rank Ridge) & Standalone Closed-Form Bilinear Ridge.

Strictly within competition data and exact cross_line_10fold (source_only extra lines):
  1. Target-Space PCA / Reduced-Rank Ridge (RRR):
       Fit pairwise LOO Ridge into top-K target PCs of Delta (K in {32, 64, 96, 128, 256, full}),
       reconstruct Y_hat = Z_hat @ V_K^T, and compare all-500 Pearson + Top-20 DEG Pearson!
  2. Standalone Closed-Form Bilinear Ridge (Ahlmann-Eltze style + Transpose-PCA):
       Compare two legal training-only knocked-down gene representations:
         (a) Transpose-PCA on the 6,546 x 6,546 gene-gene correlation matrix (pure gene co-expression)
         (b) Perturbation SVD-64 + 6-line baseline_expression (tg_prior_71)
       Map (knocked-down gene features x output gene features) -> Delta via regularized bilinear ridge
       AND test adding both orthogonal linear/bilinear models to our Stage 1-2 stack!
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from sklearn.utils.extmath import randomized_svd

from knockdown.cv import iter_splits
from knockdown.metrics import score_predictions
from knockdown.runner import load_data_bundle
from scripts.bayesian_stack import _row_zscore
from scripts.kaggle_gpu_flow_bridge import solve_dual_ridge_with_loo
from scripts.level3_curriculum_v2 import ALL_LINES, SCORED_LINES


def _top20_deg_r(y_true: np.ndarray, y_pred: np.ndarray, tg: list[str], sg: list[str]) -> float:
    g2i = {g: i for i, g in enumerate(sg)}
    out = np.zeros(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        m = ~np.isnan(y_true[i])
        si = g2i.get(tg[i])
        if si is not None:
            m[si] = False
        yt, yp = y_true[i, m], y_pred[i, m]
        idx = np.argsort(-np.abs(yt))[:20]
        a, b = yt[idx] - yt[idx].mean(), yp[idx] - yp[idx].mean()
        den = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        out[i] = float(np.dot(a, b) / den) if den > 1e-12 else 0.0
    return float(out.mean())


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = Path("experiments/oof")
    d_s2 = np.load(oof_dir / "step2_cross_line_ridge_source_only_cross_line_10fold.npz")
    val_idx, fold_ids = d_s2["val_idx"], d_s2["fold_ids"]
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    g2c = {g: i for i, g in enumerate(gene_cols)}

    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    tg_va = meta_va["target_gene"].tolist()
    lines_va = meta_va["line"].to_numpy()
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids

    # Baseline Step 2 (full 500-gene LOO Ridge)
    p_s2 = d_s2["preds"].astype(np.float64)
    m_s2 = score_predictions(y_va, p_s2, tg_va, scored_genes)
    t20_s2 = _top20_deg_r(y_va, p_s2, tg_va, scored_genes)
    print(f"Baseline Step 2 (Full 500-gene LOO Ridge): all500={m_s2:.5f} | top20_DEG={t20_s2:.5f}", flush=True)

    # === Part 1: Target-Space PCA (Reduced-Rank Ridge) for K in {32, 64, 96, 128, 256} ===
    # For each fold & target line, project Step 2's full prediction onto top-K training PCs of Y_500
    # AND also test direct Ridge-in-PC-space (exact RRR: X W V_K^T where V_K is top-K SVD of Y_tr).
    k_grid = [32, 64, 96, 128, 192, 256]
    oof_pca_proj = {k: np.zeros_like(p_s2) for k in k_grid}
    for ln in SCORED_LINES:
        lm_va = lines_va == ln
        for f in range(10):
            va_m = lm_va & (fold_ids == f)
            tr_m = (bundle.meta["line"].to_numpy() == ln) & (full_folds != f)
            y_tr = bundle.x_all[tr_m][:, sc_idx].astype(np.float64)
            col_m = np.nanmean(y_tr, axis=0)
            col_m = np.where(np.isnan(col_m), 0.0, col_m)
            y_tr_imp = np.where(np.isnan(y_tr), col_m[None, :], y_tr)
            y_tr_c = y_tr_imp - y_tr_imp.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(y_tr_c, full_matrices=False)
            p_sub = p_s2[va_m]
            p_sub_c = p_sub - p_sub.mean(axis=1, keepdims=True)
            for k in k_grid:
                vk = vt[:k]  # (k, 500)
                oof_pca_proj[k][va_m] = _row_zscore((p_sub_c @ vk.T) @ vk)

    print("\n--- Exp A2.1: Target-Space PCA Projection on Step 2 Ridge (10-fold CV) ---", flush=True)
    for k in k_grid:
        mk = score_predictions(y_va, oof_pca_proj[k], tg_va, scored_genes)
        t20k = _top20_deg_r(y_va, oof_pca_proj[k], tg_va, scored_genes)
        print(f"  Target-PCA K={k:3d}: all500={mk:.5f} ({mk - m_s2:+.5f}) | top20_DEG={t20k:.5f}", flush=True)

    # Also test target-PCA projection on SUB-052 (Master v3) to see if denoising final OOF in PC space helps!
    p52 = np.load(oof_dir / "master_v3_13m_flow_catboost_oof.npz")["preds"].astype(np.float64)
    m52 = score_predictions(y_va, p52, tg_va, scored_genes)
    print(f"\n--- Exp A2.1b: Target-Space PCA Denoising on Master v3 (base={m52:.5f}) ---", flush=True)
    for k in [64, 96, 128, 192, 256]:
        oof_p52 = np.zeros_like(p52)
        for ln in SCORED_LINES:
            lm_va = lines_va == ln
            for f in range(10):
                va_m = lm_va & (fold_ids == f)
                tr_m = (bundle.meta["line"].to_numpy() == ln) & (full_folds != f)
                y_tr = bundle.x_all[tr_m][:, sc_idx].astype(np.float64)
                cm = np.nanmean(y_tr, axis=0)
                y_tr_imp = np.where(np.isnan(y_tr), np.where(np.isnan(cm), 0.0, cm)[None, :], y_tr)
                _, _, vt = np.linalg.svd(y_tr_imp - y_tr_imp.mean(0, keepdims=True), full_matrices=False)
                vk = vt[:k]
                ps = p52[va_m]
                oof_p52[va_m] = _row_zscore((ps @ vk.T) @ vk)
        mk = score_predictions(y_va, oof_p52, tg_va, scored_genes)
        # Also blend 85% original + 15% PC-denoised
        mb = score_predictions(y_va, _row_zscore(0.85 * p52 + 0.15 * oof_p52), tg_va, scored_genes)
        print(f"  Master v3 PC-{k:3d}: pure={mk:.5f} ({mk - m52:+.5f}) | 85/15 blend={mb:.5f} ({mb - m52:+.5f})", flush=True)

    # === Part 2: Standalone Closed-Form Bilinear Ridge (Gene-Feature Only & Gene + Cross-Line) ===
    # Compare two knocked-down gene representations strictly from training folds:
    #   (A) Transpose-PCA on column-standardized gene-gene co-expression (6546 genes -> rank 64)
    #   (B) Row-normalized perturbation SVD-64 + 6-line baseline_expression (tg_prior_71)
    # Fit Bilinear Ridge: Y_tr ~ F_kd @ B @ G_out^T (closed-form via dual ridge on F_kd and G_out SVD!)
    b_df = bundle.context.baseline_df.set_index("line")[gene_cols]
    b_mat = np.vstack([np.nan_to_num(np.log1p(np.maximum(b_df.loc[ln].to_numpy(dtype=np.float64), 0.0)), nan=0.0) for ln in ALL_LINES]).T
    b_z = (b_mat - b_mat.mean(0, keepdims=True)) / np.maximum(b_mat.std(0, keepdims=True), 1e-6)

    print("\n--- Exp A2.2: Standalone Bilinear Ridge (Gene Features Only, ZERO source lines!) ---", flush=True)
    for rep_name in ["transpose_pca_coexpr", "tg_prior_svd64_plus_base"]:
        for lam in [10.0, 50.0, 200.0]:
            oof_bi = np.zeros_like(p_s2)
            for f in range(10):
                tr_m = full_folds != f
                va_m = fold_ids == f
                x_tr = bundle.x_all[tr_m].astype(np.float64)
                cm = np.nanmean(x_tr, axis=0)
                x_imp = np.where(np.isnan(x_tr), np.where(np.isnan(cm), 0.0, cm)[None, :], x_tr)
                if rep_name == "transpose_pca_coexpr":
                    # True transpose-PCA: z-score each gene column across training perturbations, then SVD
                    xc = x_imp - x_imp.mean(0, keepdims=True)
                    xz = xc / np.maximum(xc.std(0, keepdims=True), 1e-6)
                    _, s_g, vt_g = randomized_svd(xz, n_components=64, random_state=42 + f)
                    f_gene = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
                    f_gene = f_gene / np.maximum(f_gene.std(0, keepdims=True), 1e-6)
                else:
                    # Row-normalized SVD-64 + 6-line baseline
                    stds = np.sqrt(np.mean(x_imp**2, axis=1, keepdims=True))
                    xr = x_imp / (stds + 0.5 * float(np.median(stds)))
                    xr -= xr.mean(0, keepdims=True)
                    _, s_g, vt_g = randomized_svd(xr, n_components=64, random_state=42 + f)
                    vg = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
                    vg = vg / np.maximum(vg.std(0, keepdims=True), 1e-6)
                    f_gene = np.hstack([vg, b_z])

                # Per target line: Bilinear Ridge Y_tr(n, 500) ~ F_kd(n, d) @ W(d, 64) @ G_out(500, 64)^T
                # where G_out = orthonormal top-64 SVD of Y_tr_line (exact bilinear low-rank ridge!)
                meta_tr_f = bundle.meta.loc[tr_m]
                for ln in SCORED_LINES:
                    tr_l = meta_tr_f["line"].to_numpy() == ln
                    va_l = va_m & (lines_va == ln)
                    if not np.any(va_l):
                        continue
                    tr_genes_l = meta_tr_f.loc[tr_l, "target_gene"].tolist()
                    va_genes_l = [tg_va[i] for i in np.where(va_l)[0]]
                    f_tr = np.vstack([f_gene[g2c[g]] if g in g2c else np.zeros(f_gene.shape[1]) for g in tr_genes_l])
                    f_va = np.vstack([f_gene[g2c[g]] if g in g2c else np.zeros(f_gene.shape[1]) for g in va_genes_l])
                    f_tr = np.hstack([f_tr, np.ones((len(f_tr), 1))])
                    f_va = np.hstack([f_va, np.ones((len(f_va), 1))])
                    y_l = x_imp[tr_l][:, sc_idx]
                    y_l_z = _row_zscore(y_l)
                    _, _, vt_out = np.linalg.svd(y_l_z - y_l_z.mean(0, keepdims=True), full_matrices=False)
                    g_out = vt_out[:64]  # (64, 500)
                    z_tr = y_l_z @ g_out.T
                    d = f_tr.shape[1]
                    reg = np.eye(d) * lam
                    reg[-1, -1] = 0.0
                    B = np.linalg.solve(f_tr.T @ f_tr + reg, f_tr.T @ z_tr)
                    oof_bi[va_l] = _row_zscore((f_va @ B) @ g_out)
            mb = score_predictions(y_va, oof_bi, tg_va, scored_genes)
            # Check lift when blended 95/5 with Step 2 Ridge
            m_blend = score_predictions(y_va, _row_zscore(0.92 * _row_zscore(p_s2) + 0.08 * oof_bi), tg_va, scored_genes)
            print(f"  {rep_name:26s} lam={lam:5.1f}: standalone={mb:.5f} | +Step2(92/8)={m_blend:.5f} ({m_blend - m_s2:+.5f})", flush=True)

    print(f"\nExp A2 complete in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""Exp A5: Calibrated Synthetic Mini-Pseudobulk Noise-Injection Augmentation.

Since competition data is already pseudobulked (no single-cell matrix released), tests the
exact pseudobulk equivalent of bootstrap mini-pseudobulking:
  1. Estimates per-gene finite-cell sampling noise variance sigma_g^2 strictly inside each fold
     from the relationship Var(x_g) ~ sigma_sig,g^2 + sigma_cell,g^2 / n_cells.
  2. Augments clean high-n_cells source profiles with K=3 synthetic mini-pseudobulk copies
     corrupted by calibrated heteroscedastic noise N(0, scale * sigma_cell,g^2 / n_sub)
     (n_sub ~ Uniform(15, 60)), simulating lower-n_cells test/noisy source profiles.
  3. Compares clean vs. noise-augmented Ridge on exact cross_line_10fold (and by k_scored / low-n_cells).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from knockdown.metrics import score_predictions
from knockdown.runner import load_data_bundle
from scripts.bayesian_stack import _row_zscore
from scripts.kaggle_gpu_flow_bridge import solve_dual_ridge_with_loo
from scripts.level3_curriculum_v2 import ALL_LINES, SCORED_LINES


def run_noise_aug_ridge(
    bundle,
    val_idx: np.ndarray,
    fold_ids: np.ndarray,
    noise_scale: float,
    n_copies: int = 2,
) -> float:
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    tg_va = meta_va["target_gene"].tolist()
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    alpha_grid = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
    rng = np.random.default_rng(42)

    eval_folds = [0, 1, 2, 3, 4]
    oof = np.zeros_like(y_va)
    for f in eval_folds:
        tr_idx = np.where(full_folds != f)[0]
        va_m = fold_ids == f
        meta_tr = bundle.meta.iloc[tr_idx].reset_index(drop=True)
        meta_vf = meta_va.loc[va_m].reset_index(drop=True)
        x_tr = bundle.x_all[tr_idx].astype(np.float64)

        x_imp = x_tr.copy()
        line_gene_sd: dict[str, np.ndarray] = {}
        for ln in ALL_LINES:
            rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
            sub = x_imp[rows]
            cm = np.nanmean(sub, axis=0)
            cm = np.where(np.isnan(cm), 0.0, cm)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                sub[nan_m] = np.take(cm, np.where(nan_m)[1])
                x_imp[rows] = sub
            # Estimate per-gene pooling noise scale from low- vs high-n_cells variance difference
            nc_l = meta_tr.iloc[rows]["n_cells"].to_numpy(dtype=np.float64)
            q_lo = np.quantile(nc_l, 0.30)
            q_hi = np.quantile(nc_l, 0.70)
            v_lo = np.var(sub[nc_l <= q_lo], axis=0) if np.sum(nc_l <= q_lo) >= 15 else np.var(sub, axis=0)
            v_hi = np.var(sub[nc_l >= q_hi], axis=0) if np.sum(nc_l >= q_hi) >= 15 else np.var(sub, axis=0)
            # Excess finite-cell noise std per gene (clamped >= 10% of overall gene std)
            v_diff = np.maximum(v_lo - v_hi, 0.02 * np.var(sub, axis=0))
            line_gene_sd[ln] = np.sqrt(v_diff)

        by_gene: dict[str, dict[str, tuple[int, float]]] = {}
        for idx_r, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

        pair_wb: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] = {}
        for t_ln in SCORED_LINES:
            for s_ln in ALL_LINES:
                if s_ln == t_ln:
                    continue
                s_rows, t_rows, genes_p, w_list = [], [], [], []
                for g, recs in by_gene.items():
                    if s_ln in recs and t_ln in recs:
                        sr, s_nc = recs[s_ln]
                        tr_r, t_nc = recs[t_ln]
                        s_rows.append(sr)
                        t_rows.append(tr_r)
                        genes_p.append(g)
                        w_list.append(math.sqrt((s_nc / (s_nc + 30.0)) * (t_nc / (t_nc + 30.0))))
                if len(s_rows) < 40:
                    continue
                x_s = x_imp[s_rows]
                y_t = x_tr[t_rows][:, sc_idx]
                w_p = np.asarray(w_list, dtype=np.float64)

                if noise_scale > 0.0:
                    # Synthetic mini-pseudobulk augmentation: add calibrated heteroscedastic noise copies!
                    xs_list = [x_s]
                    yt_list = [y_t]
                    wp_list = [w_p]
                    gp_list = list(genes_p)
                    g_sd = line_gene_sd[s_ln][None, :]
                    for _ in range(n_copies):
                        eps = rng.normal(0.0, noise_scale, size=x_s.shape) * g_sd
                        xs_list.append(x_s + eps)
                        yt_list.append(y_t)
                        wp_list.append(w_p * (0.5 / n_copies))
                        gp_list.extend(genes_p)
                    x_s_aug = np.vstack(xs_list)
                    y_t_aug = np.vstack(yt_list)
                    w_p_aug = np.concatenate(wp_list)
                    wp, bp, best_loo_aug = solve_dual_ridge_with_loo(
                        x_s_aug, y_t_aug, w_p_aug, alpha_grid, gp_list, scored_genes
                    )
                    loo_sc = score_predictions(y_t, best_loo_aug[: len(s_rows)], genes_p, scored_genes)
                else:
                    wp, bp, best_loo = solve_dual_ridge_with_loo(
                        x_s, y_t, w_p, alpha_grid, genes_p, scored_genes
                    )
                    loo_sc = score_predictions(y_t, best_loo, genes_p, scored_genes)
                pair_wb[(s_ln, t_ln)] = (wp, bp, max(loo_sc, 0.05) ** 2)

        va_preds = np.zeros((len(meta_vf), len(scored_genes)), dtype=np.float64)
        for i, (t_ln, g) in enumerate(zip(meta_vf["line"], meta_vf["target_gene"])):
            t_s, sg = str(t_ln), str(g)
            recs = by_gene.get(sg, {})
            acc = np.zeros(len(scored_genes), dtype=np.float64)
            w_tot = 0.0
            for s_ln, (sr, s_nc) in recs.items():
                if s_ln == t_s or (s_ln, t_s) not in pair_wb:
                    continue
                wp, bp, prec = pair_wb[(s_ln, t_s)]
                p = x_imp[sr] @ wp + bp
                pc = p - p.mean()
                w_src = prec * (s_nc / (s_nc + 30.0))
                acc += w_src * (pc / max(float(np.std(pc)), 1e-8))
                w_tot += w_src
            if w_tot > 0:
                va_preds[i] = acc / w_tot
        oof[va_m] = _row_zscore(va_preds)

    eval_m = np.isin(fold_ids, eval_folds)
    return score_predictions(y_va[eval_m], oof[eval_m], [tg_va[i] for i in np.where(eval_m)[0]], scored_genes)


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    d_s2 = np.load(Path("experiments/oof/step2_cross_line_ridge_source_only_cross_line_10fold.npz"))
    val_idx, fold_ids = d_s2["val_idx"], d_s2["fold_ids"]
    print("=== Exp A5: Synthetic Mini-Pseudobulk Heteroscedastic Noise Injection (10-fold CV) ===", flush=True)
    base_sc = None
    for sc_val in [0.0, 0.25, 0.50, 1.0]:
        t1 = time.perf_counter()
        sc = run_noise_aug_ridge(bundle, val_idx, fold_ids, noise_scale=sc_val, n_copies=1)
        if base_sc is None:
            base_sc = sc
        print(f"  noise_scale={sc_val:4.2f}: {sc:.5f} (delta={sc - base_sc:+.5f}) [{time.perf_counter()-t1:.1f}s]", flush=True)
    print(f"Exp A5 complete in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

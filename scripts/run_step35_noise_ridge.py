"""Step 35: Synthetic Mini-Pseudobulk Noise-Injected Pairwise LOO Ridge + Inference Source-RMS Weighting.

Combines our three verified audit wins on exact cross_line_10fold (100% competition data):
  - Exp A5: Calibrated per-gene heteroscedastic finite-cell pooling noise augmentation (noise_scale=0.25)
  - Exp A3: Inference-time relative source knockdown strength weighting (RMS_s / line_median_RMS)
  - Full-train source lookup (by_gene_full) at test time (zero leakage)

Saves:
  - experiments/oof/step35_cpu_noise_ridge_source_only_cross_line_10fold.npz
  - submissions/SUB-057_step35_cpu_noise_ridge.csv
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np

from knockdown.metrics import score_predictions
from knockdown.paths import get_project_root
from knockdown.runner import append_experiment_row, load_data_bundle, write_test_submission
from scripts.bayesian_stack import _row_zscore
from scripts.kaggle_gpu_flow_bridge import solve_dual_ridge_with_loo
from scripts.level3_curriculum_v2 import ALL_LINES, SCORED_LINES


def _prep_imputed_and_noise_sd(
    x_raw: np.ndarray, meta_df, sc_idx: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float], np.ndarray]:
    x_imp = x_raw.astype(np.float64).copy()
    line_gene_sd: dict[str, np.ndarray] = {}
    line_med_rms: dict[str, float] = {}
    row_rms = np.zeros(len(meta_df), dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ln in ALL_LINES:
            rows = np.where(meta_df["line"].to_numpy() == ln)[0]
            sub = x_imp[rows]
            cm = np.nanmean(sub, axis=0)
            cm = np.where(np.isnan(cm), 0.0, cm)
            nm = np.isnan(sub)
            if np.any(nm):
                sub[nm] = np.take(cm, np.where(nm)[1])
                x_imp[rows] = sub
            r_ln = np.sqrt(np.mean(sub[:, sc_idx] ** 2, axis=1))
            row_rms[rows] = r_ln
            line_med_rms[ln] = max(float(np.median(r_ln)), 1e-6)
            nc_l = meta_df.iloc[rows]["n_cells"].to_numpy(dtype=np.float64)
            q_lo, q_hi = np.quantile(nc_l, 0.30), np.quantile(nc_l, 0.70)
            v_lo = np.var(sub[nc_l <= q_lo], axis=0) if np.sum(nc_l <= q_lo) >= 15 else np.var(sub, axis=0)
            v_hi = np.var(sub[nc_l >= q_hi], axis=0) if np.sum(nc_l >= q_hi) >= 15 else np.var(sub, axis=0)
            v_diff = np.maximum(v_lo - v_hi, 0.02 * np.var(sub, axis=0))
            line_gene_sd[ln] = np.sqrt(v_diff)
    return x_imp, line_gene_sd, line_med_rms, row_rms


def _fit_all_pairs(
    x_tr: np.ndarray,
    x_imp: np.ndarray,
    line_gene_sd: dict[str, np.ndarray],
    by_gene: dict[str, dict[str, tuple[int, float]]],
    sc_idx: np.ndarray,
    scored_genes: list[str],
    noise_scale: float = 0.25,
    n_copies: int = 2,
    seed: int = 42,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]]:
    alpha_grid = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
    rng = np.random.default_rng(seed)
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
            y_t = x_tr[t_rows][:, sc_idx].astype(np.float64)
            w_p = np.asarray(w_list, dtype=np.float64)
            xs_list, yt_list, wp_list, gp_list = [x_s], [y_t], [w_p], list(genes_p)
            g_sd = line_gene_sd[s_ln][None, :]
            for _ in range(n_copies):
                xs_list.append(x_s + rng.normal(0.0, noise_scale, size=x_s.shape) * g_sd)
                yt_list.append(y_t)
                wp_list.append(w_p * (0.5 / n_copies))
                gp_list.extend(genes_p)
            wp, bp, best_loo = solve_dual_ridge_with_loo(
                np.vstack(xs_list), np.vstack(yt_list), np.concatenate(wp_list),
                alpha_grid, gp_list, scored_genes,
            )
            loo_sc = score_predictions(y_t, best_loo[: len(s_rows)], genes_p, scored_genes)
            pair_wb[(s_ln, t_ln)] = (wp, bp, max(loo_sc, 0.05) ** 2)
    return pair_wb


def _predict_rows(
    meta_q,
    by_gene: dict[str, dict[str, tuple[int, float]]],
    x_imp: np.ndarray,
    row_rms: np.ndarray,
    line_med_rms: dict[str, float],
    pair_wb: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]],
    n_sc: int,
) -> np.ndarray:
    preds = np.zeros((len(meta_q), n_sc), dtype=np.float64)
    for i, (t_ln, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        t_s, sg = str(t_ln), str(g)
        recs = by_gene.get(sg, {})
        acc = np.zeros(n_sc, dtype=np.float64)
        w_tot = 0.0
        for s_ln, (sr, s_nc) in recs.items():
            if s_ln == t_s or (s_ln, t_s) not in pair_wb:
                continue
            wp, bp, prec = pair_wb[(s_ln, t_s)]
            p = x_imp[sr] @ wp + bp
            pc = p - p.mean()
            w_src = prec * (s_nc / (s_nc + 30.0)) * float(np.clip(row_rms[sr] / line_med_rms[s_ln], 0.35, 2.5))
            acc += w_src * (pc / max(float(np.std(pc)), 1e-8))
            w_tot += w_src
        if w_tot > 0:
            preds[i] = acc / w_tot
    return _row_zscore(preds)


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    d_s2 = np.load(oof_dir / "step2_cross_line_ridge_source_only_cross_line_10fold.npz")
    val_idx, fold_ids, k_scored = d_s2["val_idx"], d_s2["fold_ids"], d_s2["k_scored"]
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    tg_va = meta_va["target_gene"].tolist()
    lines_va = meta_va["line"].to_numpy()
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids

    # Full-train imputed matrix for test queries (by_gene_full)
    x_imp_full, line_sd_full, line_med_full, row_rms_full = _prep_imputed_and_noise_sd(bundle.x_all, bundle.meta, sc_idx)
    by_gene_full: dict[str, dict[str, tuple[int, float]]] = {}
    for ir, (ln, g, nc) in enumerate(zip(bundle.meta["line"], bundle.meta["target_gene"], bundle.meta["n_cells"])):
        by_gene_full.setdefault(str(g), {})[str(ln)] = (ir, float(nc))

    oof = np.zeros_like(y_va)
    te_accum = np.zeros((len(bundle.test_df), len(scored_genes)), dtype=np.float64)

    print("=== Step 35: Mini-Pseudobulk Noise Ridge (0.25, 2 copies) + Inference Source-RMS ===", flush=True)
    for f in range(10):
        tf = time.perf_counter()
        tr_idx = np.where(full_folds != f)[0]
        va_m = fold_ids == f
        meta_tr = bundle.meta.iloc[tr_idx].reset_index(drop=True)
        meta_vf = meta_va.loc[va_m].reset_index(drop=True)
        x_tr = bundle.x_all[tr_idx]
        x_imp_tr, line_sd_tr, line_med_tr, row_rms_tr = _prep_imputed_and_noise_sd(x_tr, meta_tr, sc_idx)
        by_gene_tr: dict[str, dict[str, tuple[int, float]]] = {}
        for ir, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene_tr.setdefault(str(g), {})[str(ln)] = (ir, float(nc))

        pair_wb = _fit_all_pairs(
            x_tr, x_imp_tr, line_sd_tr, by_gene_tr, sc_idx, scored_genes,
            noise_scale=0.25, n_copies=2, seed=42 + f,
        )
        oof[va_m] = _predict_rows(meta_vf, by_gene_tr, x_imp_tr, row_rms_tr, line_med_tr, pair_wb, len(scored_genes))
        te_accum += _predict_rows(bundle.test_df, by_gene_full, x_imp_full, row_rms_full, line_med_full, pair_wb, len(scored_genes)) / 10.0
        sc_f = score_predictions(y_va[va_m], oof[va_m], [tg_va[i] for i in np.where(va_m)[0]], scored_genes)
        print(f"  Fold {f:02d} ({time.perf_counter()-tf:5.1f}s): {sc_f:.5f}", flush=True)

    # Full-refit test predictions (50% 10-fold bag + 50% 100%-train refit for max test accuracy!)
    pair_wb_full = _fit_all_pairs(
        bundle.x_all, x_imp_full, line_sd_full, by_gene_full, sc_idx, scored_genes,
        noise_scale=0.25, n_copies=2, seed=999,
    )
    te_refit = _predict_rows(bundle.test_df, by_gene_full, x_imp_full, row_rms_full, line_med_full, pair_wb_full, len(scored_genes))
    te_final = _row_zscore(0.5 * _row_zscore(te_accum) + 0.5 * te_refit)

    m_all, r_all = score_predictions(y_va, oof, tg_va, scored_genes, return_per_entry=True)
    pl = {ln: round(float(r_all[lines_va == ln].mean()), 4) for ln in SCORED_LINES}
    m_s2 = score_predictions(y_va, d_s2["preds"].astype(np.float64), tg_va, scored_genes)
    print(f"\n=== Step 35 Complete ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  Step 35 Noise+RMS Ridge: {m_all:.5f} (vs Step 2 {m_s2:.5f}: {m_all - m_s2:+.5f}) | {pl}", flush=True)

    np.savez_compressed(
        oof_dir / "step35_cpu_noise_ridge_source_only_cross_line_10fold.npz",
        val_idx=val_idx,
        preds=oof.astype(np.float32),
        fold_ids=fold_ids,
        k_scored=k_scored,
    )
    out_path, rep = write_test_submission(bundle, te_final, "SUB-057_step35_cpu_noise_ridge.csv")
    print(f"Saved {out_path} ({rep})")
    append_experiment_row(
        title="step35_cpu_noise_ridge_mini_pseudobulk_rms",
        model_family="HeteroscedasticNoiseRidge",
        cv_scheme="cross_line_10fold",
        cv_pearson=m_all,
        script="scripts/run_step35_noise_ridge.py",
        notes=f"noise_scale=0.25, n_copies=2, infer_src_rms_weight=True; vs Step2={m_all-m_s2:+.5f}; per_line={pl}",
    )


if __name__ == "__main__":
    main()

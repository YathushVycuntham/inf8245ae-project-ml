"""Exp A3 (Fast): Pseudobulk Escaper Filtering, Efficiency/SNR Weighting & Source-Agreement Downweighting.

Precomputes fold-strict imputed matrices & cross-line agreement ONCE across all modes (5 folds, N=2,281)
so all 8 variants complete in ~90s total with zero leakage.
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np

from knockdown.metrics import score_predictions
from knockdown.runner import load_data_bundle
from scripts.bayesian_stack import _row_zscore
from scripts.kaggle_gpu_flow_bridge import solve_dual_ridge_with_loo
from scripts.level3_curriculum_v2 import ALL_LINES, SCORED_LINES


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    d_s2 = np.load(Path("experiments/oof/step2_cross_line_ridge_source_only_cross_line_10fold.npz"))
    val_idx, fold_ids = d_s2["val_idx"], d_s2["fold_ids"]
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    tg_va = meta_va["target_gene"].tolist()
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    alpha_grid = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)

    eval_folds = [0, 1, 2, 3, 4]
    modes = [
        "baseline",
        "escaper_hard_000",
        "escaper_hard_005",
        "escaper_soft",
        "snr_rms",
        "escaper_soft_plus_snr",
        "infer_src_rms_weight",
        "infer_src_agree_weight",
    ]
    oof_map = {m: np.zeros_like(y_va) for m in modes}

    print(f"=== Exp A3: Escaper Filtering & Efficiency/SNR Weighting (5 folds, N={int(np.isin(fold_ids, eval_folds).sum())}) ===", flush=True)
    for f in eval_folds:
        tf = time.perf_counter()
        tr_idx = np.where(full_folds != f)[0]
        va_m = fold_ids == f
        meta_tr = bundle.meta.iloc[tr_idx].reset_index(drop=True)
        meta_vf = meta_va.loc[va_m].reset_index(drop=True)
        x_tr = bundle.x_all[tr_idx].astype(np.float64)

        x_imp = x_tr.copy()
        line_med_rms: dict[str, float] = {}
        row_rms = np.zeros(len(meta_tr), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ln in ALL_LINES:
                rows = np.where(meta_tr["line"].to_numpy() == ln)[0]
                sub = x_imp[rows]
                cm = np.nanmean(sub, axis=0)
                cm = np.where(np.isnan(cm), 0.0, cm)
                nan_m = np.isnan(sub)
                if np.any(nan_m):
                    sub[nan_m] = np.take(cm, np.where(nan_m)[1])
                    x_imp[rows] = sub
                r_ln = np.sqrt(np.mean(sub[:, sc_idx] ** 2, axis=1))
                row_rms[rows] = r_ln
                line_med_rms[ln] = max(float(np.median(r_ln)), 1e-6)

        by_gene: dict[str, dict[str, tuple[int, float]]] = {}
        for idx_r, (ln, g, nc) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])):
            by_gene.setdefault(str(g), {})[str(ln)] = (idx_r, float(nc))

        row_xcorr = np.full(len(meta_tr), 0.30, dtype=np.float64)
        for g, recs in by_gene.items():
            if len(recs) < 2:
                continue
            items = list(recs.items())
            for ln1, (r1, _) in items:
                v1 = x_imp[r1, sc_idx]
                v1c = v1 - v1.mean()
                n1 = float(np.sqrt(np.dot(v1c, v1c)))
                if n1 < 1e-12:
                    row_xcorr[r1] = 0.0
                    continue
                cs = []
                for ln2, (r2, _) in items:
                    if ln2 == ln1:
                        continue
                    v2 = x_imp[r2, sc_idx]
                    v2c = v2 - v2.mean()
                    n2 = float(np.sqrt(np.dot(v2c, v2c)))
                    if n2 > 1e-12:
                        cs.append(float(np.dot(v1c, v2c) / (n1 * n2)))
                if cs:
                    row_xcorr[r1] = float(np.mean(cs))

        # Fit baseline pair_wb ONCE and reuse it for inference-only modes!
        base_pair_wb: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float]] = {}
        for mode in modes:
            if mode.startswith("infer_"):
                pair_wb = base_pair_wb
            else:
                pair_wb = {}
                for t_ln in SCORED_LINES:
                    for s_ln in ALL_LINES:
                        if s_ln == t_ln:
                            continue
                        s_rows, t_rows, genes_p, w_list = [], [], [], []
                        for g, recs in by_gene.items():
                            if s_ln in recs and t_ln in recs:
                                sr, s_nc = recs[s_ln]
                                tr_r, t_nc = recs[t_ln]
                                w = math.sqrt((s_nc / (s_nc + 30.0)) * (t_nc / (t_nc + 30.0)))
                                if mode == "escaper_hard_005" and (row_xcorr[sr] < 0.05 or row_xcorr[tr_r] < 0.05):
                                    continue
                                elif mode == "escaper_hard_000" and (row_xcorr[sr] < 0.0 or row_xcorr[tr_r] < 0.0):
                                    continue
                                elif mode == "escaper_soft":
                                    ws = float(np.clip((row_xcorr[sr] + 0.05) / 0.35, 0.15, 1.0))
                                    wt = float(np.clip((row_xcorr[tr_r] + 0.05) / 0.35, 0.15, 1.0))
                                    w *= math.sqrt(ws * wt)
                                elif mode == "snr_rms":
                                    rs = float(np.clip(row_rms[sr] / line_med_rms[s_ln], 0.4, 2.0))
                                    rt = float(np.clip(row_rms[tr_r] / line_med_rms[t_ln], 0.4, 2.0))
                                    w *= math.sqrt(rs * rt)
                                elif mode == "escaper_soft_plus_snr":
                                    ws = float(np.clip((row_xcorr[sr] + 0.05) / 0.35, 0.15, 1.0))
                                    wt = float(np.clip((row_xcorr[tr_r] + 0.05) / 0.35, 0.15, 1.0))
                                    rs = float(np.clip(row_rms[sr] / line_med_rms[s_ln], 0.5, 1.8))
                                    w *= math.sqrt(ws * wt) * math.sqrt(rs)
                                s_rows.append(sr)
                                t_rows.append(tr_r)
                                genes_p.append(g)
                                w_list.append(w)
                        if len(s_rows) < 40:
                            continue
                        wp, bp, best_loo = solve_dual_ridge_with_loo(
                            x_imp[s_rows], x_tr[t_rows][:, sc_idx], np.asarray(w_list, dtype=np.float64),
                            alpha_grid, genes_p, scored_genes,
                        )
                        loo_sc = score_predictions(x_tr[t_rows][:, sc_idx], best_loo, genes_p, scored_genes)
                        pair_wb[(s_ln, t_ln)] = (wp, bp, max(loo_sc, 0.05) ** 2)
                if mode == "baseline":
                    base_pair_wb = pair_wb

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
                    if mode == "infer_src_rms_weight":
                        w_src *= float(np.clip(row_rms[sr] / line_med_rms[s_ln], 0.35, 2.5))
                    elif mode == "infer_src_agree_weight":
                        w_src *= float(np.clip((row_xcorr[sr] + 0.10) / 0.35, 0.25, 1.5))
                    acc += w_src * (pc / max(float(np.std(pc)), 1e-8))
                    w_tot += w_src
                if w_tot > 0:
                    va_preds[i] = acc / w_tot
            oof_map[mode][va_m] = _row_zscore(va_preds)
        print(f"  Fold {f:02d} done ({time.perf_counter()-tf:.1f}s)", flush=True)

    eval_m = np.isin(fold_ids, eval_folds)
    tg_e = [tg_va[i] for i in np.where(eval_m)[0]]
    base_sc = score_predictions(y_va[eval_m], oof_map["baseline"][eval_m], tg_e, scored_genes)
    print(f"\n--- Exp A3 Results (5-fold Pairwise LOO Ridge, total {time.perf_counter()-t0:.1f}s) ---")
    for m in modes:
        sc = score_predictions(y_va[eval_m], oof_map[m][eval_m], tg_e, scored_genes)
        print(f"  {m:26s}: {sc:.5f} (delta={sc - base_sc:+.5f})", flush=True)


if __name__ == "__main__":
    main()

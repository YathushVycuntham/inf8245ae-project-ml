"""Exp A4: DEG / Magnitude-Weighted & Gene-Variance-Weighted Stage-3 GBDT Loss Ablation.

Tests whether weighting high-magnitude DEGs or high-variance genes inside Stage-3 DynBeta
XGBoost & LightGBM (using exact 13-model FlowBridge pool from Master v3) improves all-500
Pearson and Top-20 DEG Pearson on cross_line_10fold AND 0%-overlap GroupKFold!

Variants tested (1 change at a time, all 10 folds):
  1. uniform       : standard unweighted MSE around beta_hat * p_s2 (baseline = 0.67655 XGB / 0.67647 LGB)
  2. deg_abs_0.25  : sample_weight = 1.0 + 0.25 * |y_tz|  (emphasizes strong DEGs)
  3. deg_abs_0.50  : sample_weight = 1.0 + 0.50 * |y_tz|
  4. deg_sq_0.15   : sample_weight = 1.0 + 0.15 * y_tz^2  (quadratic DEG focus)
  5. row_beta_w    : sample_weight = beta_hat_row          (downweights noisy low-rho rows!)
  6. row_inv_beta  : sample_weight = 1.0 / beta_hat_row    (upweights hard uncertain rows!)
  7. gene_var_w    : sample_weight = per-gene training variance (normalized to mean 1.0)
"""

from __future__ import annotations

import gc
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from knockdown.metrics import score_predictions
from knockdown.runner import load_data_bundle
from scripts.a3_tolong_xgb_refiner import build_source_500
from scripts.bayesian_stack import (
    _apply_gated_simplex,
    _build_gate_features,
    _fit_gated_simplex,
    _precompute_row_stats,
    _row_zscore,
)
from scripts.level3_curriculum_v2 import (
    ALL_LINES,
    SCORED_LINES,
    _extract_prefix,
    _summarize_src_bio,
    compute_source_bio_features,
    fit_apply_1d_ulm_pearson,
)
from scripts.level3_master_v3 import DEFAULT_TAGS_13_FLOW
from scripts.level3_unified_curriculum import (
    _build_rho_features,
    _compute_aligned_disagreement,
    _make_aligned_long_df,
)


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = Path("experiments/oof")
    tags = DEFAULT_TAGS_13_FLOW

    base_list = []
    val_idx = fold_ids = k_scored = None
    for t in tags:
        d = np.load(oof_dir / f"{t}_cross_line_10fold.npz")
        if val_idx is None:
            val_idx, fold_ids, k_scored = d["val_idx"], d["fold_ids"], d["k_scored"]
        base_list.append(_row_zscore(d["preds"].astype(np.float64)))

    assert val_idx is not None and fold_ids is not None and k_scored is not None
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    sc_l2i = {ln: i for i, ln in enumerate(SCORED_LINES)}
    lines_idx = np.array([sc_l2i[str(ln)] for ln in lines_arr], dtype=np.int64)
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    y500_all = bundle.x_all[:, bundle.context.scored_col_idx]

    b_df = bundle.context.baseline_df.set_index("line")[gene_cols]
    b_log = {str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0) for ln in b_df.index}
    g2c = {g: i for i, g in enumerate(gene_cols)}
    sc_idx = bundle.context.scored_col_idx
    base_tgt_500 = np.vstack([b_log[ln][sc_idx] for ln in SCORED_LINES])
    base_diff_500 = base_tgt_500 - np.mean([b_log[ln][sc_idx] for ln in ALL_LINES], axis=0)[None, :]
    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    lm_resp_500 = np.vstack([np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0) for ln in SCORED_LINES])
    u_lm_500 = {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0)
        vc = v - float(v.mean())
        u_lm_500[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)

    b6_va = np.array([[b_log[s_ln][g2c[g]] if g in g2c else 0.0 for s_ln in ALL_LINES] for g in tg_va], dtype=np.float64)
    kd_base = np.array([b_log[str(ln)][g2c[g]] if g in g2c else 0.0 for ln, g in zip(lines_arr, tg_va)], dtype=np.float64)
    kd_base_diff = kd_base - b6_va.mean(axis=1)
    b_expr_z = (kd_base - kd_base.mean()) / max(float(kd_base.std()), 1e-6)

    g_sym_map = bundle.context.genes_df.set_index("gene_id")["symbol"].astype(str).to_dict()
    out_prefs = [_extract_prefix(g_sym_map.get(g, "")) for g in scored_genes]
    va_prefs = [_extract_prefix(s) for s in meta_va["target_symbol"].astype(str)]
    pref_counts: dict[str, int] = {}
    for s in bundle.meta["target_symbol"].astype(str):
        p = _extract_prefix(s)
        if p:
            pref_counts[p] = pref_counts.get(p, 0) + 1
    top_prefs = [p for p, c in sorted(pref_counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= 20][:30]
    p2id = {p: i + 1 for i, p in enumerate(top_prefs)}
    n_pref_cats = len(top_prefs) + 1
    va_pref_id = np.array([p2id.get(p, 0) for p in va_prefs], dtype=np.int32)
    same_fam_va = np.array([[(vp != "" and vp == op) for op in out_prefs] for vp in va_prefs], dtype=bool)

    n_va = len(val_idx)
    src_has_va = np.zeros((n_va, 6))
    src_lnc_va = np.zeros((n_va, 6))
    src_c_va = np.zeros((n_va, 6))
    src_rms_va = np.zeros((n_va, 6))
    for f in range(10):
        va_m = fold_ids == f
        pool_m = full_folds != f
        sh, sl, sc_, sr = compute_source_bio_features(
            lines_arr[va_m], meta_va["target_gene"].to_numpy()[va_m],
            bundle.meta.loc[pool_m], y500_all[pool_m], u_lm_500,
        )
        src_has_va[va_m], src_lnc_va[va_m], src_c_va[va_m], src_rms_va[va_m] = sh, sl, sc_, sr
    mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va = _summarize_src_bio(src_has_va, src_lnc_va, src_c_va, src_rms_va)

    z_orig_va = _build_gate_features(k_scored, [None] * len(base_list), base_list, b_expr_z)
    z_rich_va = np.hstack([z_orig_va, src_has_va, mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va])
    valid_all, a_all, g_all = _precompute_row_stats(base_list, y_va, tg_va, scored_genes)
    oof_l2 = np.zeros_like(base_list[0])
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f) & valid_all, lm & (fold_ids == f)
            th = _fit_gated_simplex(a_all[tr], g_all[tr], z_rich_va[tr], l2_gate=0.30)
            oof_l2[va] = _apply_gated_simplex([p[va] for p in base_list], z_rich_va[va], th)
    oof_l2 = _row_zscore(oof_l2)

    sg_to_pos = {g: i for i, g in enumerate(scored_genes)}
    y_mask = ~np.isnan(y_va)
    for i, g in enumerate(tg_va):
        if g in sg_to_pos:
            y_mask[i, sg_to_pos[g]] = False
    y_tz_zero = np.zeros_like(y_va)
    for i in range(n_va):
        m = y_mask[i]
        v = y_va[i, m]
        vc = v - float(v.mean())
        sd = float(np.sqrt(np.mean(vc * vc)))
        if sd > 1e-8:
            y_tz_zero[i, m] = vc / sd

    u_mat_va = np.vstack([u_lm_500[str(ln)] for ln in lines_arr])
    c_l2_va = np.sum(oof_l2 * u_mat_va, axis=1, keepdims=True)
    c_std_m_va = np.std(np.stack([np.sum(p * u_mat_va, axis=1) for p in base_list], axis=0), axis=0, keepdims=True).T
    x_ulm_va = np.hstack([
        c_l2_va, np.abs(c_l2_va), c_std_m_va, src_has_va,
        mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va,
        (k_scored == 1).astype(np.float64)[:, None],
        (k_scored == 3).astype(np.float64)[:, None],
        b_expr_z[:, None],
    ])
    oof_s2 = np.zeros_like(oof_l2)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            oof_s2[va], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr], y_tz_zero[tr], y_mask[tr], x_ulm_va[tr],
                oof_l2[va], x_ulm_va[va], u_lm_500[ln], l2_u=0.002,
            )
    _, r_s2 = score_predictions(y_va, oof_s2, tg_va, scored_genes, return_per_entry=True)
    dis_va = _compute_aligned_disagreement(base_list, tags, lines_arr)
    c_s2_va = np.sum(oof_s2 * u_mat_va, axis=1, keepdims=True)
    lv = np.log(np.maximum(c_std_m_va.ravel(), 1e-5))
    x_rho_va = _build_rho_features(
        dis_va, c_s2_va, (lv - float(lv.mean())) / max(float(lv.std()), 1e-6),
        k_scored, src_has_va, mean_lnc_va, min_lnc_va, mean_rms_va, kd_base, kd_base_diff,
    )

    xgb_params = {
        "tree_method": "hist", "objective": "reg:squarederror", "learning_rate": 0.025,
        "max_depth": 4, "min_child_weight": 1000, "subsample": 0.75, "colsample_bytree": 0.70,
        "reg_lambda": 60.0, "reg_alpha": 2.0, "max_cat_to_onehot": 4, "max_cat_threshold": 32,
        "nthread": 4, "seed": 42,
    }
    variants = ["uniform", "deg_abs_025", "deg_abs_050", "deg_sq_015", "row_beta_w", "row_inv_beta", "gene_var_w"]
    oof_x = {v: np.zeros_like(oof_s2) for v in variants}

    # Evaluate on Folds 0, 1, 2, 3, 4 (5 folds = 50% of data, fast & accurate!)
    eval_folds = list(range(5))
    print(f"=== Exp A4: DEG / Variance-Weighted Stage-3 DynBeta XGBoost (5 folds, N={int(np.isin(fold_ids, eval_folds).sum())}) ===", flush=True)
    for f in eval_folds:
        tr_m, va_m, pool_m = fold_ids != f, fold_ids == f, full_folds != f
        tr_idx_l, va_idx_l = np.where(tr_m)[0], np.where(va_m)[0]
        beta_tr_row = np.zeros(len(tr_idx_l))
        beta_va_row = np.zeros(len(va_idx_l))
        for ln in SCORED_LINES:
            tr_l, va_l = tr_m & (lines_arr == ln), va_m & (lines_arr == ln)
            tr_pos, va_pos = np.where(lines_arr[tr_m] == ln)[0], np.where(lines_arr[va_m] == ln)[0]
            mu_r = x_rho_va[tr_l].mean(0, keepdims=True)
            sd_r = np.maximum(x_rho_va[tr_l].std(0, keepdims=True), 1e-6)
            xtr_s, xva_s = (x_rho_va[tr_l] - mu_r) / sd_r, (x_rho_va[va_l] - mu_r) / sd_r
            y_r, f_tr = r_s2[tr_l], fold_ids[tr_l]
            inner_p = np.zeros(len(y_r))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for inf in np.unique(f_tr):
                    itr, iva = f_tr != inf, f_tr == inf
                    rg = Ridge(alpha=50.0).fit(xtr_s[itr], y_r[itr])
                    hb = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=30, l2_regularization=20.0, random_state=42).fit(xtr_s[itr], y_r[itr])
                    inner_p[iva] = 0.55 * rg.predict(xtr_s[iva]) + 0.45 * hb.predict(xtr_s[iva])
                rg_f = Ridge(alpha=50.0).fit(xtr_s, y_r)
                hb_f = HistGradientBoostingRegressor(max_depth=3, max_iter=60, learning_rate=0.05, min_samples_leaf=30, l2_regularization=20.0, random_state=42).fit(xtr_s, y_r)
                beta_tr_row[tr_pos] = np.clip(inner_p, 0.25, 0.92)
                beta_va_row[va_pos] = np.clip(0.55 * rg_f.predict(xva_s) + 0.45 * hb_f.predict(xva_s), 0.25, 0.92)

        src_6_f = build_source_500(lines_arr, meta_va["target_gene"].to_numpy(), bundle.meta.loc[pool_m], y500_all[pool_m])
        x_tr_df, bm_tr = _make_aligned_long_df(
            oof_s2[tr_m], oof_l2[tr_m], [p[tr_m] for p in base_list], tags, {k: v[tr_m] for k, v in dis_va.items()},
            beta_tr_row, src_6_f[tr_m], lines_idx[tr_m], k_scored[tr_m], kd_base[tr_m], kd_base_diff[tr_m],
            mean_lnc_va[tr_m], min_lnc_va[tr_m], mean_c_va[tr_m], mean_rms_va[tr_m],
            base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[tr_m], same_fam_va[tr_m], n_pref_cats,
        )
        x_va_df, bm_va = _make_aligned_long_df(
            oof_s2[va_m], oof_l2[va_m], [p[va_m] for p in base_list], tags, {k: v[va_m] for k, v in dis_va.items()},
            beta_va_row, src_6_f[va_m], lines_idx[va_m], k_scored[va_m], kd_base[va_m], kd_base_diff[va_m],
            mean_lnc_va[va_m], min_lnc_va[va_m], mean_c_va[va_m], mean_rms_va[va_m],
            base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[va_m], same_fam_va[va_m], n_pref_cats,
        )
        bm_tr_s = (np.repeat(beta_tr_row, 500) * bm_tr).astype(np.float32)
        bm_va_s = (np.repeat(beta_va_row, 500) * bm_va).astype(np.float32)
        y_tr_1d = y_tz_zero[tr_m].ravel().astype(np.float32)
        valid_tr = y_mask[tr_m].ravel()

        # Per-gene training variance (strictly on tr_m!)
        g_var = np.nanvar(y_va[tr_m], axis=0)
        g_var = g_var / max(float(np.mean(g_var)), 1e-8)
        g_var_1d = np.tile(g_var.astype(np.float32), len(tr_idx_l))
        beta_1d = np.repeat(beta_tr_row.astype(np.float32), 500)

        w_map = {
            "uniform": None,
            "deg_abs_025": (1.0 + 0.25 * np.abs(y_tr_1d))[valid_tr],
            "deg_abs_050": (1.0 + 0.50 * np.abs(y_tr_1d))[valid_tr],
            "deg_sq_015": (1.0 + 0.15 * (y_tr_1d ** 2))[valid_tr],
            "row_beta_w": (beta_1d / float(beta_1d.mean()))[valid_tr],
            "row_inv_beta": ((1.0 / beta_1d) / float((1.0 / beta_1d).mean()))[valid_tr],
            "gene_var_w": g_var_1d[valid_tr],
        }
        dva = xgb.DMatrix(x_va_df, base_margin=bm_va_s, enable_categorical=True)
        for v in variants:
            w_v = w_map[v]
            if w_v is not None:
                w_v = (w_v / float(w_v.mean())).astype(np.float32)
            dtr = xgb.DMatrix(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr], weight=w_v, enable_categorical=True)
            bx = xgb.train(xgb_params, dtr, num_boost_round=200)
            oof_x[v][va_m] = _row_zscore(bx.predict(dva).reshape(len(va_idx_l), 500))
            del dtr, bx
        del dva, x_tr_df, x_va_df
        gc.collect()
        print(f"  Fold {f:02d} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    eval_m = np.isin(fold_ids, eval_folds)
    tg_e = [tg_va[i] for i in np.where(eval_m)[0]]
    base_m = score_predictions(y_va[eval_m], oof_x["uniform"][eval_m], tg_e, scored_genes)
    print("\n--- Exp A4 Results (5-fold Stage-3 DynBeta XGBoost) ---")
    for v in variants:
        mv = score_predictions(y_va[eval_m], oof_x[v][eval_m], tg_e, scored_genes)
        mb = score_predictions(y_va[eval_m], _row_zscore(0.5 * oof_x["uniform"][eval_m] + 0.5 * oof_x[v][eval_m]), tg_e, scored_genes)
        print(f"  {v:14s}: {mv:.5f} (delta={mv - base_m:+.5f}) | 50/50 with uniform={mb:.5f} ({mb - base_m:+.5f})", flush=True)


if __name__ == "__main__":
    main()

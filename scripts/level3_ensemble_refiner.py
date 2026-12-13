"""Level-3 Per-Line Beta-Scaled to_long Residual Ensemble (XGBoost + LightGBM).

Upgrades ``scripts/a3_tolong_xgb_refiner.py`` cleanly with:
  1. 7-model Level-2 Context-Gated Stack (Steps 2, 15, 17, 18, 21, 22, 26) -> 0.67454 CV.
  2. Exact per-line ``beta_l`` base_margin pre-scaling fit strictly inside training folds
     (removing the K562 vs. Jurkat regression-to-the-mean margin bias).
  3. 50/50 Level-3 ensemble of depth-wise XGBoost and leaf-wise LightGBM on Assignment-3
     ``to_long`` features (``t=40`` trees, nested 10-fold CV = 0.67496).
"""

from __future__ import annotations

import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from knockdown.paths import get_project_root, get_submissions_dir
from knockdown.runner import (
    append_experiment_row,
    append_submission_row,
    load_data_bundle,
    write_test_submission,
)
from scripts.a3_tolong_xgb_refiner import build_source_500
from scripts.bayesian_stack import (
    _apply_gated_simplex,
    _build_gate_features,
    _fit_gated_simplex,
    _precompute_row_stats,
    _row_zscore,
)
from scripts.kaggle_gpu_swa_grok_resnet import ALL_LINES, SCORED_LINES, score_pearson


def make_enriched_long(
    p_stack: np.ndarray,
    base_preds: dict[str, np.ndarray],
    src_6: np.ndarray,
    lines_idx: np.ndarray,
    k_scored: np.ndarray,
    kd_base: np.ndarray,
    base_tgt_500: np.ndarray,
    base_diff_500: np.ndarray,
    lm_resp_500: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build enriched Assignment-3 to_long feature table of shape (N * 500, F)."""
    n, g_n = p_stack.shape
    ps = p_stack.astype(np.float32)
    p2 = base_preds["s2"].astype(np.float32)
    p15 = base_preds["s15"].astype(np.float32)
    p17 = base_preds["s17"].astype(np.float32)
    p18 = base_preds["s18"].astype(np.float32)
    p21 = base_preds["s21"].astype(np.float32)
    p22 = base_preds["s22"].astype(np.float32)
    p26 = base_preds["s26"].astype(np.float32)

    nn5 = np.stack([p17, p18, p21, p22, p26], axis=0)
    all7 = np.stack([p2, p15, p17, p18, p21, p22, p26], axis=0)
    std_nn = np.std(nn5, axis=0).astype(np.float32)
    std_all = np.std(all7, axis=0).astype(np.float32)
    rng_nn = (np.max(nn5, axis=0) - np.min(nn5, axis=0)).astype(np.float32)
    row_std_nn = np.repeat(np.mean(std_nn, axis=1).astype(np.float32), g_n)

    diff_moe_base = (0.5 * (p21 + p26) - 0.5 * (p17 + p18)).astype(np.float32)
    diff_flow_disc = (p22 - 0.5 * (p21 + p26)).astype(np.float32)
    diff_gp_nn = (p15 - ps).astype(np.float32)
    diff_attn_raw = (p17 - p18).astype(np.float32)
    diff_nn_ridge = (ps - p2).astype(np.float32)
    diff_m4_m3 = (p26 - p21).astype(np.float32)

    s_cnt = (~np.isnan(src_6)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = np.where(
            s_cnt > 0, np.nansum(src_6, axis=1) / np.maximum(s_cnt, 1), np.nan
        ).astype(np.float32)
        s_std = np.where(s_cnt >= 2, np.nanstd(src_6, axis=1), np.nan).astype(np.float32)

    bt = base_tgt_500[lines_idx].astype(np.float32)
    bd = base_diff_500[lines_idx].astype(np.float32)
    lm = lm_resp_500[lines_idx].astype(np.float32)

    cols: dict[str, object] = {
        "p_stack": ps.ravel(),
        "p_stack_abs": np.abs(ps).ravel(),
        "p_s2": p2.ravel(),
        "p_s15": p15.ravel(),
        "p_s17": p17.ravel(),
        "p_s18": p18.ravel(),
        "p_s21": p21.ravel(),
        "p_s22": p22.ravel(),
        "p_s26": p26.ravel(),
        "std_nn": std_nn.ravel(),
        "std_all": std_all.ravel(),
        "rng_nn": rng_nn.ravel(),
        "row_std_nn": row_std_nn,
        "diff_moe_base": diff_moe_base.ravel(),
        "diff_flow_disc": diff_flow_disc.ravel(),
        "diff_gp_nn": diff_gp_nn.ravel(),
        "diff_attn_raw": diff_attn_raw.ravel(),
        "diff_nn_ridge": diff_nn_ridge.ravel(),
        "diff_m4_m3": diff_m4_m3.ravel(),
        "source_mean": s_mean.ravel(),
        "source_std": s_std.ravel(),
        "source_cnt": s_cnt.astype(np.float32).ravel(),
        "baseline_target": bt.ravel(),
        "baseline_diff": bd.ravel(),
        "line_mean_resp": lm.ravel(),
        "k_scored": np.repeat(k_scored.astype(np.float32), g_n),
        "kd_baseline": np.repeat(kd_base.astype(np.float32), g_n),
        "line": pd.Categorical(np.repeat(lines_idx, g_n), categories=range(4)),
        "gene": pd.Categorical(np.tile(np.arange(g_n, dtype=np.int32), n), categories=range(g_n)),
    }
    for k_i, ln in enumerate(ALL_LINES):
        cols[f"src_{ln}"] = src_6[:, k_i, :].ravel()

    return pd.DataFrame(cols), ps.ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-3 Per-Line Beta XGB+LGB Refiner.")
    parser.add_argument("--l2-gate", type=float, default=0.02)
    parser.add_argument("--n-trees", type=int, default=40)
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()

    keys = ["s2", "s15", "s17", "s18", "s21", "s22", "s26"]
    tags = {
        "s2": "step2_cross_line_ridge_source_only",
        "s15": "step15_subspace_bayesian_gp_source_only",
        "s17": "step17_gpu_bioaug_crossline_attn_source_only",
        "s18": "step18_gpu_bioaug_raw6546_source_only",
        "s21": "step21_gpu_unified_moe_source_only",
        "s22": "step22_gpu_flow_bridge_source_only",
        "s26": "step26_gpu_unified_moe4_source_only",
    }
    sub_files = {
        "s2": "SUB-002_step2_cross_line_ridge.csv",
        "s15": "SUB-022_step15_subspace_bayesian_gp.csv",
        "s17": "SUB-025_step17_gpu_bioaug_crossline_attn.csv",
        "s18": "SUB-026_step18_gpu_bioaug_raw6546.csv",
        "s21": "SUB-031_step21_gpu_unified_moe.csv",
        "s22": "SUB-032_step22_gpu_flow_bridge.csv",
        "s26": "SUB-039_step26_gpu_unified_moe4.csv",
    }

    data = {k: np.load(oof_dir / f"{tags[k]}_cross_line_10fold.npz") for k in keys}
    val_idx = data["s17"]["val_idx"]
    fold_ids = data["s17"]["fold_ids"]
    k_scored = data["s17"]["k_scored"]

    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    sc_l2i = {ln: i for i, ln in enumerate(SCORED_LINES)}
    lines_idx = np.array([sc_l2i[str(ln)] for ln in lines_arr], dtype=np.int32)

    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    y500_all = bundle.x_all[:, bundle.context.scored_col_idx].astype(np.float64)

    b_df = bundle.context.baseline_df.set_index("line")[list(bundle.context.gene_cols)]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    g2c = {g: i for i, g in enumerate(bundle.context.gene_cols)}
    sc_idx = bundle.context.scored_col_idx
    base_tgt_500 = np.vstack([b_log[ln][sc_idx] for ln in SCORED_LINES])
    base_mean_500 = np.mean([b_log[ln][sc_idx] for ln in ALL_LINES], axis=0)
    base_diff_500 = base_tgt_500 - base_mean_500[None, :]
    lm_df = bundle.context.line_mean_df.set_index("line")[list(bundle.context.gene_cols)]
    lm_resp_500 = np.vstack(
        [
            np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0)
            for ln in SCORED_LINES
        ]
    )
    kd_base = np.array(
        [
            b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0
            for ln, g in zip(meta_va["line"], meta_va["target_gene"])
        ],
        dtype=np.float64,
    )
    b_expr_z = (kd_base - np.mean(kd_base)) / max(float(np.std(kd_base)), 1e-6)

    # Level-2 Context-Gated Stack OOF
    base_preds = {k: _row_zscore(data[k]["preds"].astype(np.float64)) for k in keys}
    loaded = [base_preds[k] for k in keys]
    z_oof = _build_gate_features(k_scored, [None] * len(keys), loaded, b_expr_z)
    valid_all, a_all, g_all = _precompute_row_stats(loaded, y_va, tg_va, scored_genes)

    oof_stack = np.zeros_like(loaded[0])
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f) & valid_all, lm & (fold_ids == f)
            th = _fit_gated_simplex(a_all[tr], g_all[tr], z_oof[tr], l2_gate=args.l2_gate)
            oof_stack[va] = _apply_gated_simplex([p[va] for p in loaded], z_oof[va], th)
    oof_stack = _row_zscore(oof_stack)
    m_base, r_base = score_pearson(y_va, oof_stack, tg_va, scored_genes)
    f_base = [float(np.mean(r_base[fold_ids == f])) for f in range(10)]
    print(f"Level-2 7-Model Stack OOF (s2,15,17,18,21,22,26): {m_base:.5f}", flush=True)

    # Test Level-2 stack
    test_preds = {
        k: _row_zscore(pd.read_csv(sub_dir / sub_files[k])[scored_genes].to_numpy(dtype=np.float64))
        for k in keys
    }
    te_loaded = [test_preds[k] for k in keys]
    sc_meta = bundle.meta.loc[~bundle.meta["extra_line"]]
    g_cnt = sc_meta.groupby("target_gene")["line"].nunique().to_dict()
    k_te = np.array(
        [int(g_cnt.get(str(g), 1)) for g in bundle.test_df["target_gene"]], dtype=np.int64
    )
    kd_base_te = np.array(
        [
            b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0
            for ln, g in zip(bundle.test_df["line"], bundle.test_df["target_gene"])
        ],
        dtype=np.float64,
    )
    b_te_z = (kd_base_te - np.mean(kd_base_te)) / max(float(np.std(kd_base_te)), 1e-6)
    z_te = _build_gate_features(k_te, [None] * len(keys), te_loaded, b_te_z)

    te_lines = bundle.test_df["line"].to_numpy()
    te_lines_idx = np.array([sc_l2i[str(ln)] for ln in te_lines], dtype=np.int32)
    te_stack = np.zeros_like(te_loaded[0])
    for ln in SCORED_LINES:
        tr_l = (lines_arr == ln) & valid_all
        te_l = te_lines == ln
        th = _fit_gated_simplex(a_all[tr_l], g_all[tr_l], z_oof[tr_l], l2_gate=args.l2_gate)
        te_stack[te_l] = _apply_gated_simplex([p[te_l] for p in te_loaded], z_te[te_l], th)
    te_stack = _row_zscore(te_stack)

    src_6_te = build_source_500(
        te_lines, bundle.test_df["target_gene"].to_numpy(), bundle.meta, y500_all
    )
    x_te_df, bm_te = make_enriched_long(
        te_stack, test_preds, src_6_te, te_lines_idx, k_te, kd_base_te,
        base_tgt_500, base_diff_500, lm_resp_500,
    )
    te_lines_1d = np.repeat(te_lines_idx, len(scored_genes))

    # Pearson-aligned masked row-z-scored targets
    g2i_sc = {g: i for i, g in enumerate(scored_genes)}
    y_mask = ~np.isnan(y_va)
    for r_i, tg in enumerate(tg_va):
        si = g2i_sc.get(tg)
        if si is not None:
            y_mask[r_i, si] = False
    y_cnt = np.maximum(y_mask.sum(axis=1, keepdims=True), 1)
    y_zero = np.where(y_mask, y_va, 0.0)
    y_m = y_zero.sum(axis=1, keepdims=True) / y_cnt
    y_c = np.where(y_mask, y_zero - y_m, 0.0)
    y_std = np.sqrt(np.sum(y_c * y_c, axis=1, keepdims=True) / y_cnt)
    y_target_z = np.where(y_mask, y_c / np.maximum(y_std, 1e-6), np.nan).astype(np.float32)

    oof_xgb = np.zeros_like(oof_stack)
    oof_lgb = np.zeros_like(oof_stack)
    te_xgb_accum = np.zeros_like(te_stack)
    te_lgb_accum = np.zeros_like(te_stack)

    xgb_params = {
        "tree_method": "hist",
        "objective": "reg:squarederror",
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 1000,
        "subsample": 0.75,
        "colsample_bytree": 0.75,
        "reg_lambda": 50.0,
        "reg_alpha": 2.0,
        "max_cat_to_onehot": 4,
        "max_cat_threshold": 32,
        "nthread": 4,
        "seed": 42,
    }
    lgb_params = {
        "objective": "regression",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 1000,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_lambda": 50.0,
        "reg_alpha": 2.0,
        "min_data_per_group": 200,
        "cat_smooth": 50.0,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 42,
    }

    for f in range(10):
        tf = time.perf_counter()
        va_m = fold_ids == f
        tr_m = ~va_m
        pool_mask = full_folds != f
        src_6_f = build_source_500(
            lines_arr,
            meta_va["target_gene"].to_numpy(),
            bundle.meta.loc[pool_mask],
            y500_all[pool_mask],
        )
        tr_idx = np.where(tr_m)[0]
        va_idx_local = np.where(va_m)[0]

        x_tr_df, bm_tr = make_enriched_long(
            oof_stack[tr_idx], {k: v[tr_idx] for k, v in base_preds.items()}, src_6_f[tr_idx],
            lines_idx[tr_idx], k_scored[tr_idx], kd_base[tr_idx],
            base_tgt_500, base_diff_500, lm_resp_500,
        )
        y_tr_1d = y_target_z[tr_idx].ravel()
        valid_tr = ~np.isnan(y_tr_1d)

        tr_lines_1d = np.repeat(lines_idx[tr_idx], len(scored_genes))
        va_lines_1d = np.repeat(lines_idx[va_idx_local], len(scored_genes))
        beta_l = np.zeros(4, dtype=np.float64)
        for l_i in range(4):
            ml = valid_tr & (tr_lines_1d == l_i)
            beta_l[l_i] = float(
                np.dot(bm_tr[ml], y_tr_1d[ml]) / max(float(np.dot(bm_tr[ml], bm_tr[ml])), 1e-8)
            )
        bm_tr_s = (beta_l[tr_lines_1d] * bm_tr).astype(np.float32)

        x_va_df, bm_va = make_enriched_long(
            oof_stack[va_idx_local], {k: v[va_idx_local] for k, v in base_preds.items()},
            src_6_f[va_idx_local], lines_idx[va_idx_local], k_scored[va_idx_local],
            kd_base[va_idx_local], base_tgt_500, base_diff_500, lm_resp_500,
        )
        bm_va_s = (beta_l[va_lines_1d] * bm_va).astype(np.float32)
        bm_te_s = (beta_l[te_lines_1d] * bm_te).astype(np.float32)

        dtrain = xgb.DMatrix(
            x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr],
            enable_categorical=True,
        )
        dval = xgb.DMatrix(x_va_df, base_margin=bm_va_s, enable_categorical=True)
        dtest = xgb.DMatrix(x_te_df, base_margin=bm_te_s, enable_categorical=True)
        bst_x = xgb.train(xgb_params, dtrain, num_boost_round=args.n_trees)
        oof_xgb[va_m] = _row_zscore(
            bst_x.predict(dval).reshape(len(va_idx_local), len(scored_genes))
        )
        te_xgb_accum += _row_zscore(
            bst_x.predict(dtest).reshape(len(bundle.test_df), len(scored_genes))
        ) / 10.0

        ltrain = lgb.Dataset(
            x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], init_score=bm_tr_s[valid_tr],
            free_raw_data=True,
        )
        bst_l = lgb.train(lgb_params, ltrain, num_boost_round=args.n_trees)
        oof_lgb[va_m] = _row_zscore(
            (bm_va_s + bst_l.predict(x_va_df)).reshape(len(va_idx_local), len(scored_genes))
        )
        te_lgb_accum += _row_zscore(
            (bm_te_s + bst_l.predict(x_te_df)).reshape(len(bundle.test_df), len(scored_genes))
        ) / 10.0

        fold_blend = _row_zscore(0.5 * oof_xgb[va_m] + 0.5 * oof_lgb[va_m])
        s_b = f_base[f]
        s_t = score_pearson(
            y_va[va_m], fold_blend, [tg_va[i] for i in va_idx_local], scored_genes
        )[0]
        print(
            f"  Fold {f:02d} ({time.perf_counter()-tf:4.1f}s, betas={[round(b,3) for b in beta_l]}): "
            f"base={s_b:.5f} -> t={args.n_trees}:{s_t:.5f} ({s_t-s_b:+.5f})",
            flush=True,
        )

    oof_blend = _row_zscore(0.5 * oof_xgb + 0.5 * oof_lgb)
    mx, _ = score_pearson(y_va, oof_xgb, tg_va, scored_genes)
    ml, _ = score_pearson(y_va, oof_lgb, tg_va, scored_genes)
    mb, rb = score_pearson(y_va, oof_blend, tg_va, scored_genes)
    wins = sum(1 for f in range(10) if float(np.mean(rb[fold_ids == f])) > f_base[f])
    pl = {ln: float(np.mean(rb[lines_arr == ln])) for ln in SCORED_LINES}
    print(f"\n=== Nested 10-Fold Results ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  L2 7-Model Stack: {m_base:.5f}")
    print(f"  L3 XGB (t={args.n_trees}):  {mx:.5f}")
    print(f"  L3 LGB (t={args.n_trees}):  {ml:.5f}")
    print(f"  L3 50/50 Blend:   {mb:.5f} (delta={mb-m_base:+.5f}, wins={wins}/10) | { {k: round(v, 4) for k, v in pl.items()} }")

    if args.save_sub:
        te_final = _row_zscore(0.5 * _row_zscore(te_xgb_accum) + 0.5 * _row_zscore(te_lgb_accum))
        out_path, report = write_test_submission(bundle, te_final, args.save_sub)
        print(f"\nSaved validated Level-3 submission: {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"level3_beta_xgblgb_on_7model_stack_t{args.n_trees}",
                model_family="Level3ToLongXGBLGB",
                cv_scheme="cross_line_10fold",
                cv_pearson=mb,
                script="scripts/level3_ensemble_refiner.py",
                notes=f"base_tags={list(tags.values())}; per_line_beta=True; t={args.n_trees}; per_line={pl}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=mb,
                notes=(
                    f"level3_perline_beta_xgblgb_t{args.n_trees}_on_7model_stack; "
                    f"constant_rows={report['n_constant_rows']}"
                ),
            )


if __name__ == "__main__":
    main()

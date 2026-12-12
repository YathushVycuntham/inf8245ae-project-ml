"""Level-3 Assignment-3-Style to_long Residual XGBoost Refiner (Nested 10-Fold + Test).

Directly adapts INF8245AE Assignment 3 Part B (long-format ``(entry, output_gene)``
XGBoost with categorical ``gene``, ``line``, and leak-free per-line source responses)
as a Pearson-aligned Level-3 residual booster on top of our Level-2 Context-Gated Stack.

Key insight (Pearson-aligned MSE boosting):
  - Pre-scales ``base_margin = beta * p_stack`` (``beta`` fit strictly on the 9 training
    folds) so XGBoost does not waste trees staircase-approximating linear regression-to-
    the-mean shrinkage.
  - Uses per-gene epistemic disagreement (``std_nn``) across diverse neural families
    (single-shot BioAug ResNets, Unified 3-Expert MoE, Conditional Flow/Diffusion Bridge)
    plus Assignment 3's categorical ``gene`` and biological baseline expression features.
"""

from __future__ import annotations

import argparse
import time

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
from scripts.bayesian_stack import (
    _apply_gated_simplex,
    _build_gate_features,
    _fit_gated_simplex,
    _precompute_row_stats,
    _row_zscore,
)
from scripts.kaggle_gpu_swa_grok_resnet import ALL_LINES, SCORED_LINES, score_pearson


def build_source_500(
    query_lines: np.ndarray,
    query_genes: np.ndarray,
    pool_meta: pd.DataFrame,
    pool_y500: np.ndarray,
) -> np.ndarray:
    """Leak-free per-line source responses (N, 6, 500), row-z-scored per source entry."""
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    valid = ~np.isnan(pool_y500)
    cnt = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    means = np.nansum(pool_y500, axis=1, keepdims=True) / cnt
    c = np.where(valid, pool_y500 - means, 0.0)
    stds = np.sqrt(np.sum(c * c, axis=1, keepdims=True) / cnt)
    pool_z = np.where(valid, c / np.maximum(stds, 1e-6), np.nan).astype(np.float32)

    row_of: dict[tuple[str, str], int] = {}
    for r_i, (ln, g) in enumerate(zip(pool_meta["line"], pool_meta["target_gene"])):
        row_of[(str(ln), str(g))] = r_i

    out = np.full((len(query_lines), len(ALL_LINES), pool_y500.shape[1]), np.nan, dtype=np.float32)
    for i, (q_ln, g) in enumerate(zip(query_lines, query_genes)):
        sq_ln, sg = str(q_ln), str(g)
        for s_ln in ALL_LINES:
            if s_ln == sq_ln:
                continue
            j = row_of.get((s_ln, sg))
            if j is not None:
                out[i, a2i[s_ln]] = pool_z[j]
    return out


def make_long_features(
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
    """Build Assignment-3-style to_long DataFrame of shape (N * 500, F)."""
    n, g_n = p_stack.shape
    ps = p_stack.astype(np.float32)
    p2 = base_preds["s2"].astype(np.float32)
    p17 = base_preds["s17"].astype(np.float32)
    p18 = base_preds["s18"].astype(np.float32)
    p21 = base_preds["s21"].astype(np.float32)
    p22 = base_preds["s22"].astype(np.float32)

    nn4 = np.stack([p17, p18, p21, p22], axis=0)
    std_nn = np.std(nn4, axis=0).astype(np.float32)
    diff_moe_base = (p21 - 0.5 * (p17 + p18)).astype(np.float32)
    diff_flow_disc = (p22 - p21).astype(np.float32)
    diff_attn_raw = (p17 - p18).astype(np.float32)
    diff_nn_ridge = (ps - p2).astype(np.float32)

    s_cnt = (~np.isnan(src_6)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = np.where(
            s_cnt > 0, np.nansum(src_6, axis=1) / np.maximum(s_cnt, 1), np.nan
        ).astype(np.float32)

    bt = base_tgt_500[lines_idx].astype(np.float32)
    bd = base_diff_500[lines_idx].astype(np.float32)
    lm = lm_resp_500[lines_idx].astype(np.float32)

    cols: dict[str, object] = {
        "p_stack": ps.ravel(),
        "p_stack_abs": np.abs(ps).ravel(),
        "p_s2": p2.ravel(),
        "p_s17": p17.ravel(),
        "p_s18": p18.ravel(),
        "p_s21": p21.ravel(),
        "p_s22": p22.ravel(),
        "std_nn": std_nn.ravel(),
        "diff_moe_base": diff_moe_base.ravel(),
        "diff_flow_disc": diff_flow_disc.ravel(),
        "diff_attn_raw": diff_attn_raw.ravel(),
        "diff_nn_ridge": diff_nn_ridge.ravel(),
        "source_mean": s_mean.ravel(),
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
    parser = argparse.ArgumentParser(description="Level-3 Assignment-3 to_long Residual XGBoost.")
    parser.add_argument("--l2-gate", type=float, default=0.02)
    parser.add_argument("--n-trees", type=int, default=50)
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()

    keys = ["s2", "s17", "s18", "s21", "s22"]
    tags = {
        "s2": "step2_cross_line_ridge_source_only",
        "s17": "step17_gpu_bioaug_crossline_attn_source_only",
        "s18": "step18_gpu_bioaug_raw6546_source_only",
        "s21": "step21_gpu_unified_moe_source_only",
        "s22": "step22_gpu_flow_bridge_source_only",
    }
    sub_files = {
        "s2": "SUB-002_step2_cross_line_ridge.csv",
        "s17": "SUB-025_step17_gpu_bioaug_crossline_attn.csv",
        "s18": "SUB-026_step18_gpu_bioaug_raw6546.csv",
        "s21": "SUB-031_step21_gpu_unified_moe.csv",
        "s22": "SUB-032_step22_gpu_flow_bridge.csv",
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

    # Biological baseline & line-mean features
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

    # Level-2 Context-Gated Stack OOF + Test
    base_preds = {k: _row_zscore(data[k]["preds"].astype(np.float64)) for k in keys}
    loaded = [base_preds[k] for k in keys]
    z_oof = _build_gate_features(k_scored, [None] * len(keys), loaded, b_expr_z)
    valid_all, a_all, g_all = _precompute_row_stats(loaded, y_va, tg_va, scored_genes)

    oof_stack = np.zeros_like(loaded[0])
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr = lm & (fold_ids != f) & valid_all
            va = lm & (fold_ids == f)
            th = _fit_gated_simplex(a_all[tr], g_all[tr], z_oof[tr], l2_gate=args.l2_gate)
            oof_stack[va] = _apply_gated_simplex([p[va] for p in loaded], z_oof[va], th)
    oof_stack = _row_zscore(oof_stack)
    m_base, r_base = score_pearson(y_va, oof_stack, tg_va, scored_genes)
    f_base = [float(np.mean(r_base[fold_ids == f])) for f in range(10)]
    print(f"Level-2 5-Model Stack OOF (s2,17,18,21,22): {m_base:.5f}", flush=True)

    # Load test predictions + compute test Level-2 stack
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

    # Full-train source_500 for test queries
    src_6_te = build_source_500(
        te_lines, bundle.test_df["target_gene"].to_numpy(), bundle.meta, y500_all
    )
    x_te_df, bm_te = make_long_features(
        te_stack, test_preds, src_6_te, te_lines_idx, k_te, kd_base_te,
        base_tgt_500, base_diff_500, lm_resp_500,
    )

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

    checkpoints = sorted({25, 50, 75, 100, args.n_trees})
    oof_xgb = {t: np.zeros_like(oof_stack) for t in checkpoints}
    te_xgb_accum = np.zeros_like(te_stack)
    gain_accum: dict[str, float] = {}

    params = {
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

        x_tr_df, bm_tr = make_long_features(
            oof_stack[tr_idx], {k: v[tr_idx] for k, v in base_preds.items()}, src_6_f[tr_idx],
            lines_idx[tr_idx], k_scored[tr_idx], kd_base[tr_idx],
            base_tgt_500, base_diff_500, lm_resp_500,
        )
        y_tr_1d = y_target_z[tr_idx].ravel()
        valid_tr = ~np.isnan(y_tr_1d)
        beta = float(
            np.dot(bm_tr[valid_tr], y_tr_1d[valid_tr])
            / max(float(np.dot(bm_tr[valid_tr], bm_tr[valid_tr])), 1e-8)
        )
        dtrain = xgb.DMatrix(
            x_tr_df.loc[valid_tr],
            label=y_tr_1d[valid_tr],
            base_margin=beta * bm_tr[valid_tr],
            enable_categorical=True,
        )

        x_va_df, bm_va = make_long_features(
            oof_stack[va_idx_local], {k: v[va_idx_local] for k, v in base_preds.items()},
            src_6_f[va_idx_local], lines_idx[va_idx_local], k_scored[va_idx_local],
            kd_base[va_idx_local], base_tgt_500, base_diff_500, lm_resp_500,
        )
        dval = xgb.DMatrix(x_va_df, base_margin=beta * bm_va, enable_categorical=True)
        dtest = xgb.DMatrix(x_te_df, base_margin=beta * bm_te, enable_categorical=True)

        booster = xgb.train(params, dtrain, num_boost_round=max(checkpoints))
        for t in checkpoints:
            pred_1d = booster.predict(dval, iteration_range=(0, t))
            oof_xgb[t][va_m] = _row_zscore(pred_1d.reshape(len(va_idx_local), len(scored_genes)))

        te_pred_f = booster.predict(dtest, iteration_range=(0, args.n_trees)).reshape(
            len(bundle.test_df), len(scored_genes)
        )
        te_xgb_accum += _row_zscore(te_pred_f) / 10.0

        for k_g, v_g in booster.get_score(importance_type="total_gain").items():
            gain_accum[k_g] = gain_accum.get(k_g, 0.0) + float(v_g)

        s_b = f_base[f]
        s_t = score_pearson(
            y_va[va_m], oof_xgb[args.n_trees][va_m], [tg_va[i] for i in va_idx_local], scored_genes
        )[0]
        print(
            f"  Fold {f:02d} ({time.perf_counter()-tf:4.1f}s, beta={beta:.4f}): "
            f"base={s_b:.5f} -> t={args.n_trees}:{s_t:.5f} ({s_t-s_b:+.5f})",
            flush=True,
        )

    print(f"\n=== Strict Nested 10-Fold Results ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  t =   0 (Level-2 5-Model Stack): {m_base:.5f}")
    best_m, best_pl = m_base, {}
    for t in checkpoints:
        mt, rt = score_pearson(y_va, oof_xgb[t], tg_va, scored_genes)
        ft = [float(np.mean(rt[fold_ids == f])) for f in range(10)]
        wins = sum(1 for a, b in zip(ft, f_base) if a > b)
        pl = {ln: float(np.mean(rt[lines_arr == ln])) for ln in SCORED_LINES}
        pl_r = {ln: round(v, 4) for ln, v in pl.items()}
        print(
            f"  t = {t:3d} (+A3 to_long XGB):       "
            f"{mt:.5f} (delta={mt-m_base:+.5f}, wins={wins}/10) | {pl_r}"
        )
        if t == args.n_trees:
            best_m, best_pl = mt, pl

    tot_g = sum(gain_accum.values()) or 1.0
    print("\nTop 10 features by total_gain fraction:")
    for fn, gv in sorted(gain_accum.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {fn:20s}: {100.0 * gv / tot_g:5.2f}%")

    if args.save_sub:
        out_path, report = write_test_submission(bundle, _row_zscore(te_xgb_accum), args.save_sub)
        print(f"\nSaved validated Level-3 submission: {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"a3_tolong_xgb_on_5model_moe_flow_t{args.n_trees}",
                model_family="Level3ToLongXGB",
                cv_scheme="cross_line_10fold",
                cv_pearson=best_m,
                script="scripts/a3_tolong_xgb_refiner.py",
                notes=f"base_tags={list(tags.values())}; t={args.n_trees}; per_line={best_pl}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=best_m,
                notes=(
                    f"level3_a3_tolong_xgb_t{args.n_trees}_on_5model_moe_flow; "
                    f"constant_rows={report['n_constant_rows']}"
                ),
            )


if __name__ == "__main__":
    main()

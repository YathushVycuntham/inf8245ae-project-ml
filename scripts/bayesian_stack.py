"""Level-2 Bayesian Uncertainty- & Context-Gated Simplex Stacker (Nested OOF)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from knockdown.cv import evaluate_oof
from knockdown.paths import get_project_root, get_submissions_dir
from knockdown.runner import (
    append_experiment_row,
    append_submission_row,
    load_data_bundle,
    write_test_submission,
)


def _row_zscore(preds: np.ndarray) -> np.ndarray:
    c = preds - np.mean(preds, axis=1, keepdims=True)
    std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    return c / np.maximum(std, 1e-8)


def _precompute_row_stats(
    model_preds: list[np.ndarray],
    y_true: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-row sufficient statistics ``(valid_row, a_mat, g_tens)``."""
    n_models = len(model_preds)
    n_rows = len(y_true)
    gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    yt_mask = ~np.isnan(y_true)
    for r_idx, tg in enumerate(target_genes):
        s_idx = gene_to_idx.get(tg)
        if s_idx is not None:
            yt_mask[r_idx, s_idx] = False
    yt_cnt = np.sum(yt_mask, axis=1).astype(np.float64)
    yt_zero = np.where(yt_mask, y_true, 0.0)
    yt_mean = np.sum(yt_zero, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
    yt_c = np.where(yt_mask, yt_zero - yt_mean, 0.0)
    yt_norm = np.sqrt(np.sum(yt_c * yt_c, axis=1))

    centered = []
    for p in model_preds:
        pm = np.where(yt_mask, p, 0.0)
        pmean = np.sum(pm, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
        centered.append(np.where(yt_mask, pm - pmean, 0.0))

    valid_row = (yt_cnt >= 2.0) & (yt_norm > 1e-12)
    a_mat = np.zeros((n_rows, n_models), dtype=np.float64)
    g_tens = np.zeros((n_rows, n_models, n_models), dtype=np.float64)
    for m in range(n_models):
        a_mat[valid_row, m] = (
            np.sum(yt_c[valid_row] * centered[m][valid_row], axis=1) / yt_norm[valid_row]
        )
        for k in range(m, n_models):
            dot_mk = np.sum(centered[m][valid_row] * centered[k][valid_row], axis=1)
            g_tens[valid_row, m, k] = dot_mk
            g_tens[valid_row, k, m] = dot_mk
    return valid_row, a_mat, g_tens


def _fit_gated_simplex(
    a_v: np.ndarray,
    g_v: np.ndarray,
    z_feat: np.ndarray,
    l2_gate: float = 0.05,
) -> np.ndarray:
    """Fit context-gated softmax weights ``W = softmax(z_feat @ Theta)`` maximizing Pearson.

    ``z_feat`` has shape ``(N, D)`` with column 0 equal to 1.0 (intercept); L2 penalty
    shrinks non-intercept gating weights ``Theta[1:, :]`` toward 0 (Bayesian prior!).
    """
    n_rows, n_models = a_v.shape
    n_feat = z_feat.shape[1]
    inv_n = 1.0 / max(n_rows, 1)

    def loss_and_grad(theta_flat: np.ndarray) -> tuple[float, np.ndarray]:
        theta = theta_flat.reshape(n_feat, n_models)
        logits = z_feat @ theta  # (N, M)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        w = exps / np.sum(exps, axis=1, keepdims=True)  # (N, M)

        num = np.sum(a_v * w, axis=1)
        gw = np.einsum("ijk,ik->ij", g_v, w)
        quad = np.maximum(np.sum(gw * w, axis=1), 1e-12)
        inv_sqrt = 1.0 / np.sqrt(quad)
        pear = num * inv_sqrt

        reg = 0.5 * l2_gate * float(np.sum(theta[1:] ** 2))
        loss = -float(np.sum(pear)) * inv_n + reg

        d_pear_dw = (inv_sqrt[:, None] * a_v) - ((num * (inv_sqrt ** 3))[:, None] * gw)
        grad_w = -d_pear_dw * inv_n
        dot_wg = np.sum(w * grad_w, axis=1, keepdims=True)
        grad_logits = w * (grad_w - dot_wg)  # (N, M)
        grad_theta = z_feat.T @ grad_logits  # (D, M)
        grad_theta[1:] += l2_gate * theta[1:]
        return loss, grad_theta.ravel()

    res = minimize(loss_and_grad, np.zeros(n_feat * n_models), jac=True, method="L-BFGS-B")
    return res.x.reshape(n_feat, n_models)


def _apply_gated_simplex(
    model_preds: list[np.ndarray],
    z_feat: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    logits = z_feat @ theta
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    w = exps / np.sum(exps, axis=1, keepdims=True)  # (N, M)
    out = np.zeros_like(model_preds[0])
    for m, p in enumerate(model_preds):
        out += w[:, m : m + 1] * p
    return out


def _build_gate_features(
    k_scored: np.ndarray,
    pred_vars: list[np.ndarray | None],
    model_preds: list[np.ndarray],
    baseline_tgt_expr: np.ndarray,
) -> np.ndarray:
    """Build compact Bayesian gating features: [1, I(k=1), I(k=3), pair_disagreement, log_vars]."""
    n = len(k_scored)
    cols = [
        np.ones(n, dtype=np.float64),
        (k_scored == 1).astype(np.float64),
        (k_scored == 3).astype(np.float64),
        baseline_tgt_expr,
    ]
    # Epistemic disagreement across base models (row-wise variance across z-scored models)
    stacked = np.stack(model_preds, axis=0)  # (M, N, 500)
    disagree = np.mean(np.var(stacked, axis=0), axis=1)
    cols.append((disagree - np.mean(disagree)) / max(float(np.std(disagree)), 1e-6))

    for pv in pred_vars:
        if pv is not None:
            lv = np.log(np.maximum(pv.astype(np.float64), 1e-6))
            cols.append((lv - np.mean(lv)) / max(float(np.std(lv)), 1e-6))
    return np.column_stack(cols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bayesian uncertainty-gated nested OOF stacker.")
    parser.add_argument("--scheme", default="cross_line_10fold")
    parser.add_argument(
        "--tags",
        nargs="+",
        default=[
            "step2_cross_line_ridge_source_only",
            "step3_masked_als_w0.25_source_only",
            "step4_multitask_bayesian_gp_source_only",
            "step5_pairwise_kernel_gp_source_only",
            "step6_latent_residual_lgbm_source_only",
            "step8_sixline_bayesian_gp_source_only",
        ],
    )
    parser.add_argument("--l2-gate", type=float, default=0.02)
    parser.add_argument("--sub-files", nargs="+", default=None)
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    oof_dir = get_project_root() / "experiments" / "oof"
    bundle = load_data_bundle()

    loaded: list[np.ndarray] = []
    pred_vars: list[np.ndarray | None] = []
    val_idx = fold_ids = k_scored = None
    for tag in args.tags:
        d = np.load(Path(oof_dir) / f"{tag}_{args.scheme}.npz")
        if val_idx is None:
            val_idx, fold_ids, k_scored = d["val_idx"], d["fold_ids"], d["k_scored"]
        else:
            assert np.array_equal(val_idx, d["val_idx"])
        loaded.append(_row_zscore(d["preds"].astype(np.float64)))
        pred_vars.append(d["pred_var"].astype(np.float64) if "pred_var" in d else None)

    assert val_idx is not None and fold_ids is not None and k_scored is not None
    y_true = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    meta_eval = bundle.meta.iloc[val_idx].reset_index(drop=True)
    scored_genes = list(bundle.context.scored_genes)
    lines_arr = meta_eval["line"].to_numpy()

    # Target-gene baseline expression feature
    b_df = bundle.context.baseline_df.set_index("line")[list(bundle.context.gene_cols)]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    g2c = {g: i for i, g in enumerate(bundle.context.gene_cols)}
    b_expr = np.array(
        [
            b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0
            for ln, g in zip(meta_eval["line"], meta_eval["target_gene"])
        ],
        dtype=np.float64,
    )
    b_expr = (b_expr - np.mean(b_expr)) / max(float(np.std(b_expr)), 1e-6)

    # Note: compare static simplex (intercept only) vs context/uncertainty-gated simplex!
    z_full = _build_gate_features(k_scored, pred_vars, loaded, b_expr)
    z_static = z_full[:, :1]

    valid_all, a_all, g_all = _precompute_row_stats(
        loaded, y_true, meta_eval["target_gene"].tolist(), scored_genes
    )

    for label, z_mat, l2_val in [
        ("Static Simplex (per-line)", z_static, 0.0),
        (f"Bayesian Gated (l2={args.l2_gate})", z_full, args.l2_gate),
        ("Bayesian Gated (l2=0.10)", z_full, 0.10),
        ("Bayesian Gated (l2=0.30)", z_full, 0.30),
    ]:
        oof_pred = np.zeros_like(loaded[0])
        for f in sorted(np.unique(fold_ids).tolist()):
            va_m = fold_ids == f
            tr_m = ~va_m
            for ln in np.unique(lines_arr):
                tr_l = tr_m & (lines_arr == ln) & valid_all
                va_l = va_m & (lines_arr == ln)
                theta = _fit_gated_simplex(a_all[tr_l], g_all[tr_l], z_mat[tr_l], l2_gate=l2_val)
                oof_pred[va_l] = _apply_gated_simplex(
                    [p[va_l] for p in loaded], z_mat[va_l], theta
                )
        res = evaluate_oof(
            y_true, oof_pred, meta_eval, scored_genes, fold_ids, k_scored, args.scheme
        )
        print(
            f"{label:32s}: mean={res.mean_pearson:.5f} (std={res.fold_std:.5f}) | "
            f"per_line={ {k: round(v, 4) for k, v in res.per_line.items()} }"
        )

    if args.save_sub and args.sub_files:
        # Fit context-gated simplex on full OOF using test-available features.
        sub_dir = get_submissions_dir()
        test_mats = [
            _row_zscore(pd.read_csv(sub_dir / fn)[scored_genes].to_numpy(dtype=np.float64))
            for fn in args.sub_files
        ]
        # Compute test k_scored and baseline_expr + model disagreement (no pred_var required!)
        sc_meta = bundle.meta.loc[~bundle.meta["extra_line"]]
        g_cnt = sc_meta.groupby("target_gene")["line"].nunique().to_dict()
        k_te = np.array(
            [int(g_cnt.get(g, 1)) for g in bundle.test_df["target_gene"]],
            dtype=np.int64,
        )
        b_te = np.array(
            [
                b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0
                for ln, g in zip(bundle.test_df["line"], bundle.test_df["target_gene"])
            ],
            dtype=np.float64,
        )
        b_te = (b_te - np.mean(b_te)) / max(float(np.std(b_te)), 1e-6)
        z_oof_npv = _build_gate_features(k_scored, [None] * len(loaded), loaded, b_expr)
        z_te_npv = _build_gate_features(k_te, [None] * len(test_mats), test_mats, b_te)

        # Nested CV check of test-available gated features
        oof_npv = np.zeros_like(loaded[0])
        for f in sorted(np.unique(fold_ids).tolist()):
            va_m = fold_ids == f
            tr_m = ~va_m
            for ln in np.unique(lines_arr):
                tr_l = tr_m & (lines_arr == ln) & valid_all
                va_l = va_m & (lines_arr == ln)
                th = _fit_gated_simplex(
                    a_all[tr_l], g_all[tr_l], z_oof_npv[tr_l], l2_gate=args.l2_gate
                )
                oof_npv[va_l] = _apply_gated_simplex(
                    [p[va_l] for p in loaded], z_oof_npv[va_l], th
                )
        res_npv = evaluate_oof(
            y_true, oof_npv, meta_eval, scored_genes, fold_ids, k_scored, args.scheme
        )
        print(f"Test-parity Context-Gated OOF   : mean={res_npv.mean_pearson:.5f}")

        test_blend = np.zeros_like(test_mats[0])
        te_lines = bundle.test_df["line"].to_numpy()
        for ln in np.unique(te_lines):
            tr_l = (lines_arr == ln) & valid_all
            te_l = te_lines == ln
            th = _fit_gated_simplex(
                a_all[tr_l], g_all[tr_l], z_oof_npv[tr_l], l2_gate=args.l2_gate
            )
            test_blend[te_l] = _apply_gated_simplex(
                [p[te_l] for p in test_mats], z_te_npv[te_l], th
            )
        out_path, report = write_test_submission(bundle, test_blend, args.save_sub)
        print(f"\nSaved validated stacked submission: {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"bayesian_gated_stack_{len(args.tags)}models",
                model_family="BayesianGatedStack",
                cv_scheme=args.scheme,
                cv_pearson=res_npv.mean_pearson,
                script="scripts/bayesian_stack.py",
                notes=f"tags={args.tags}; per_line={res_npv.per_line}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=res_npv.mean_pearson,
                notes=(
                    f"bayesian_gated_stack_{len(args.tags)}models; "
                    f"constant_rows={report['n_constant_rows']}"
                ),
            )


if __name__ == "__main__":
    main()

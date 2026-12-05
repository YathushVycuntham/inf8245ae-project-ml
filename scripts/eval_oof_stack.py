"""Leak-free nested OOF Bayesian/Simplex Stacking over cached baseline OOF predictions."""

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
    """Center and unit-scale each row so simplex blending aligns with Pearson correlation."""
    mean = np.mean(preds, axis=1, keepdims=True)
    c = preds - mean
    std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    return c / np.maximum(std, 1e-8)


def _fit_simplex_weights(
    model_preds: list[np.ndarray],
    y_true: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> np.ndarray:
    """Find non-negative simplex weights maximizing masked mean Pearson via L-BFGS-B."""
    n_models = len(model_preds)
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

    # Pre-center each base model's predictions on the exact same yt_mask!
    centered_models = []
    for p in model_preds:
        pm = np.where(yt_mask, p, 0.0)
        pmean = np.sum(pm, axis=1, keepdims=True) / np.maximum(yt_cnt, 1.0)[:, None]
        centered_models.append(np.where(yt_mask, pm - pmean, 0.0))

    # Precompute tiny per-row sufficient statistics:
    # a[i, m] = dot(yt_c[i], pm_c[i]) / yt_norm[i]  -> shape (N, M)
    # G[i, m, k] = dot(pm_c[i], pk_c[i])            -> shape (N, M, M)
    # Then Pearson(w) = mean_i (a[i] @ w) / sqrt(w^T G[i] w) — O(N*M^2) microseconds!!
    n_rows = len(y_true)
    valid_row = (yt_cnt >= 2.0) & (yt_norm > 1e-12)
    a_mat = np.zeros((n_rows, n_models), dtype=np.float64)
    g_tens = np.zeros((n_rows, n_models, n_models), dtype=np.float64)
    for m in range(n_models):
        a_mat[valid_row, m] = (
            np.sum(yt_c[valid_row] * centered_models[m][valid_row], axis=1) / yt_norm[valid_row]
        )
        for k in range(m, n_models):
            dot_mk = np.sum(centered_models[m][valid_row] * centered_models[k][valid_row], axis=1)
            g_tens[valid_row, m, k] = dot_mk
            g_tens[valid_row, k, m] = dot_mk

    a_v = a_mat[valid_row]
    g_v = g_tens[valid_row]
    inv_n = 1.0 / max(n_rows, 1)

    def loss_and_grad(raw_w: np.ndarray) -> tuple[float, np.ndarray]:
        exps = np.exp(raw_w - np.max(raw_w))
        w = exps / np.sum(exps)
        num = a_v @ w  # (N_v,)
        gw = np.einsum("ijk,k->ij", g_v, w)  # (N_v, M)
        quad = np.maximum(np.sum(gw * w[None, :], axis=1), 1e-12)
        inv_sqrt = 1.0 / np.sqrt(quad)
        pear = num * inv_sqrt
        loss = -float(np.sum(pear)) * inv_n

        # d(pear)/dw = inv_sqrt * a_v - (num * inv_sqrt^3) * gw
        d_pear_dw = (inv_sqrt[:, None] * a_v) - ((num * (inv_sqrt ** 3))[:, None] * gw)
        grad_w = -np.sum(d_pear_dw, axis=0) * inv_n
        # Softmax Jacobian: grad_raw = w * (grad_w - dot(w, grad_w))
        grad_raw = w * (grad_w - float(np.dot(w, grad_w)))
        return loss, grad_raw

    res = minimize(loss_and_grad, np.zeros(n_models), jac=True, method="L-BFGS-B")
    exps = np.exp(res.x - np.max(res.x))
    return exps / np.sum(exps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate nested OOF stacking.")
    parser.add_argument("--scheme", default="cross_line_10fold")
    parser.add_argument(
        "--tags",
        nargs="+",
        default=[
            "step1_weighted_shrunk_mean_source_only",
            "step2_cross_line_ridge_source_only",
            "step3_masked_als_w0.25_source_only",
        ],
    )
    parser.add_argument("--group-by-line", action="store_true")
    parser.add_argument(
        "--sub-files",
        nargs="+",
        default=[
            "SUB-001_step1_weighted_mean.csv",
            "SUB-002_step2_cross_line_ridge.csv",
            "SUB-003_step3_masked_als.csv",
        ],
    )
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    oof_dir = get_project_root() / "experiments" / "oof"
    bundle = load_data_bundle()

    loaded = []
    val_idx = None
    fold_ids = None
    k_scored = None
    for tag in args.tags:
        path = Path(oof_dir) / f"{tag}_{args.scheme}.npz"
        data = np.load(path)
        if val_idx is None:
            val_idx = data["val_idx"]
            fold_ids = data["fold_ids"]
            k_scored = data["k_scored"]
        else:
            assert np.array_equal(val_idx, data["val_idx"])
        loaded.append(_row_zscore(data["preds"].astype(np.float64)))

    assert val_idx is not None and fold_ids is not None and k_scored is not None
    y_true = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    meta_eval = bundle.meta.iloc[val_idx].reset_index(drop=True)
    scored_genes = list(bundle.context.scored_genes)

    print(f"=== Individual OOF ({args.scheme}) ===")
    for tag, preds in zip(args.tags, loaded):
        res = evaluate_oof(y_true, preds, meta_eval, scored_genes, fold_ids, k_scored, args.scheme)
        print(f"  {tag:42s}: {res.mean_pearson:.5f}")

    oof_blend = np.zeros_like(loaded[0])
    for f in sorted(np.unique(fold_ids).tolist()):
        va_m = fold_ids == f
        tr_m = ~va_m
        if args.group_by_line:
            lines_va = meta_eval.loc[va_m, "line"].to_numpy()
            for line in np.unique(lines_va):
                tr_l = tr_m & (meta_eval["line"].to_numpy() == line)
                va_l = va_m & (meta_eval["line"].to_numpy() == line)
                w = _fit_simplex_weights(
                    [p[tr_l] for p in loaded],
                    y_true[tr_l],
                    meta_eval.loc[tr_l, "target_gene"].tolist(),
                    scored_genes,
                )
                oof_blend[va_l] = sum(wi * p[va_l] for wi, p in zip(w, loaded))
        else:
            w = _fit_simplex_weights(
                [p[tr_m] for p in loaded],
                y_true[tr_m],
                meta_eval.loc[tr_m, "target_gene"].tolist(),
                scored_genes,
            )
            oof_blend[va_m] = sum(wi * p[va_m] for wi, p in zip(w, loaded))

    res_stack = evaluate_oof(
        y_true, oof_blend, meta_eval, scored_genes, fold_ids, k_scored, args.scheme
    )
    print(f"\n=== Nested OOF Simplex Stack (group_by_line={args.group_by_line}) ===")
    print(f"  mean={res_stack.mean_pearson:.5f} (std={res_stack.fold_std:.5f})")
    print(f"  per_line={res_stack.per_line}")
    print(f"  per_k={res_stack.per_k_scored}")

    # Fit full-OOF weights for reporting and optional test blending.
    full_weights: dict[str, np.ndarray] = {}
    if args.group_by_line:
        for line in np.unique(meta_eval["line"].to_numpy()):
            m_l = meta_eval["line"].to_numpy() == line
            full_weights[str(line)] = _fit_simplex_weights(
                [p[m_l] for p in loaded],
                y_true[m_l],
                meta_eval.loc[m_l, "target_gene"].tolist(),
                scored_genes,
            )
    else:
        full_weights["ALL"] = _fit_simplex_weights(
            loaded, y_true, meta_eval["target_gene"].tolist(), scored_genes
        )
    print("  full OOF weights:", {k: np.round(v, 4).tolist() for k, v in full_weights.items()})

    exp_id = ""
    if args.log:
        exp_id = append_experiment_row(
            title=f"oof_simplex_stack_step123 (by_line={args.group_by_line})",
            model_family="SimplexStack",
            cv_scheme=args.scheme,
            cv_pearson=res_stack.mean_pearson,
            script="scripts/eval_oof_stack.py",
            notes=(
                f"weights={ {k: np.round(v, 4).tolist() for k, v in full_weights.items()} }; "
                f"per_line={res_stack.per_line}"
            ),
        )

    if args.save_sub:
        sub_dir = get_submissions_dir()
        test_mats = []
        for fname in args.sub_files:
            df = pd.read_csv(sub_dir / fname)
            test_mats.append(_row_zscore(df[scored_genes].to_numpy(dtype=np.float64)))

        test_blend = np.zeros_like(test_mats[0])
        if args.group_by_line:
            test_lines = bundle.test_df["line"].to_numpy()
            for line, w in full_weights.items():
                mask = test_lines == line
                test_blend[mask] = sum(wi * m[mask] for wi, m in zip(w, test_mats))
        else:
            w = full_weights["ALL"]
            test_blend = sum(wi * m for wi, m in zip(w, test_mats))

        out_path, report = write_test_submission(bundle, test_blend, args.save_sub)
        print(f"\nSaved validated stacked submission: {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            append_submission_row(
                exp_id=exp_id or "EXP-016",
                filename=args.save_sub,
                cv_pearson=res_stack.mean_pearson,
                notes=f"oof_simplex_stack_step123; constant_rows={report['n_constant_rows']}",
            )


if __name__ == "__main__":
    main()

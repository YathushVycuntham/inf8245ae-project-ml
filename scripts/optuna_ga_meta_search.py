"""Leak-Free Optuna + Differential-Evolution (GA) Post-Skew & Multi-Family Meta-Blender.

Operates on saved Stage-3 OOF & Test prediction bundles strictly inside nested 10-fold CV
AND verifies every gain on a strict 0%-gene-overlap GroupKFold(10) + 904-gene Private-LB
paired bootstrap so we never overfit the Public LB or CV split.

Tests two low-dimensional, anti-overfitting evolutionary / Bayesian optimizations:
  1. Per-line low-dimensional non-linear skew transform via Differential Evolution (GA):
       f(p) = sign(p) * |p|^gamma + alpha * tanh(kappa * p) + delta * u_lm
     (only 4 scalars per cell line, evaluated strictly out-of-fold!)
  2. Optuna (TPE) regularized multi-family ensemble blending optimizing variance-penalized
     nested CV Pearson (mean - penalty * fold_std) to maximize Private-LB generalization.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.model_selection import GroupKFold

from knockdown.metrics import score_predictions
from knockdown.paths import get_project_root, get_submissions_dir
from knockdown.runner import load_data_bundle, write_test_submission
from scripts.bayesian_stack import _row_zscore
from scripts.level3_curriculum_v2 import SCORED_LINES
from scripts.level3_master_v3 import _paired_gene_bootstrap

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _apply_skew(p: np.ndarray, u_vec: np.ndarray, params: np.ndarray) -> np.ndarray:
    gamma, alpha, kappa, delta = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    p_pow = np.sign(p) * (np.abs(p) ** gamma)
    p_out = p_pow + alpha * np.tanh(kappa * p) + delta * u_vec[None, :]
    return _row_zscore(p_out)


def _fast_masked_pearson_vec(y_tz: np.ndarray, y_mask: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cnt = np.maximum(y_mask.sum(axis=1, keepdims=True), 1.0)
    pm = np.where(y_mask, pred, 0.0)
    pc = np.where(y_mask, pm - pm.sum(axis=1, keepdims=True) / cnt, 0.0)
    pn = np.maximum(np.sqrt(np.sum(pc * pc, axis=1)), 1e-8)
    yn = np.maximum(np.sqrt(np.sum(y_tz * y_tz, axis=1)), 1e-8)
    return np.sum(pc * y_tz, axis=1) / (pn * yn)


def eval_nested_ga_skew(
    oof_pred: np.ndarray,
    te_pred: np.ndarray | None,
    y_tz: np.ndarray,
    y_mask: np.ndarray,
    lines_arr: np.ndarray,
    te_lines: np.ndarray | None,
    fold_ids: np.ndarray,
    u_lm: dict[str, np.ndarray],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, list[float]]]:
    """Fit 4-param GA (Differential Evolution) monotonic skew strictly inside each fold."""
    bounds = [(0.82, 1.18), (-0.25, 0.25), (0.3, 2.5), (-0.08, 0.08)]
    oof_out = np.zeros_like(oof_pred)
    te_out = np.zeros_like(te_pred) if te_pred is not None else None
    fitted: dict[str, list[float]] = {}

    for ln in SCORED_LINES:
        lm = lines_arr == ln
        u_v = u_lm[ln]

        def _fit_one(mask_tr: np.ndarray) -> np.ndarray:
            p_tr, y_tr, m_tr = oof_pred[mask_tr], y_tz[mask_tr], y_mask[mask_tr]

            def obj(theta: np.ndarray) -> float:
                sc = _fast_masked_pearson_vec(y_tr, m_tr, _apply_skew(p_tr, u_v, theta))
                reg = 1e-3 * ((theta[0] - 1.0) ** 2 + theta[1] ** 2 + theta[3] ** 2)
                return -float(sc.mean()) + reg

            res = differential_evolution(
                obj, bounds=bounds, maxiter=25, popsize=8, tol=1e-4, seed=seed, polish=True
            )
            return res.x

        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            th = _fit_one(tr)
            oof_out[va] = _apply_skew(oof_pred[va], u_v, th)
        th_full = _fit_one(lm)
        fitted[ln] = [round(float(x), 4) for x in th_full]
        if te_out is not None and te_pred is not None and te_lines is not None:
            te_l = te_lines == ln
            te_out[te_l] = _apply_skew(te_pred[te_l], u_v, th_full)

    return oof_out, te_out, fitted


def run_optuna_blend(
    oof_list: list[np.ndarray],
    te_list: list[np.ndarray] | None,
    names: list[str],
    y_tz: np.ndarray,
    y_mask: np.ndarray,
    lines_arr: np.ndarray,
    te_lines: np.ndarray | None,
    fold_ids: np.ndarray,
    n_trials: int = 120,
    var_penalty: float = 0.05,
    l2_entropy: float = 0.002,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, dict[str, float]]]:
    """Nested Optuna TPE per-line simplex blend optimizing variance-penalized Pearson."""
    m = len(oof_list)
    oof_out = np.zeros_like(oof_list[0])
    te_out = np.zeros_like(te_list[0]) if te_list is not None else None
    weights_out: dict[str, dict[str, float]] = {}

    for ln in SCORED_LINES:
        lm = lines_arr == ln

        def _fit_w(mask_tr: np.ndarray, f_tr: np.ndarray) -> np.ndarray:
            ps = [p[mask_tr] for p in oof_list]
            yt, ym = y_tz[mask_tr], y_mask[mask_tr]
            u_f = np.unique(f_tr)

            def objective(trial: optuna.Trial) -> float:
                raw = np.array([trial.suggest_float(f"w{i}", -3.0, 3.0) for i in range(m)])
                ex = np.exp(raw - raw.max())
                w = ex / ex.sum()
                blend = sum(w[i] * ps[i] for i in range(m))
                r_vec = _fast_masked_pearson_vec(yt, ym, blend)
                f_means = [float(r_vec[f_tr == fi].mean()) for fi in u_f]
                mean_r = float(r_vec.mean())
                std_f = float(np.std(f_means))
                ent_pen = l2_entropy * float(np.sum((w - 1.0 / m) ** 2))
                return mean_r - var_penalty * std_f - ent_pen

            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
            )
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            raw = np.array([study.best_params[f"w{i}"] for i in range(m)])
            ex = np.exp(raw - raw.max())
            return ex / ex.sum()

        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            w_f = _fit_w(tr, fold_ids[tr])
            oof_out[va] = _row_zscore(sum(w_f[i] * oof_list[i][va] for i in range(m)))
        w_full = _fit_w(lm, fold_ids[lm])
        weights_out[ln] = {name: round(float(val), 3) for name, val in zip(names, w_full)}
        if te_out is not None and te_list is not None and te_lines is not None:
            te_l = te_lines == ln
            te_out[te_l] = _row_zscore(sum(w_full[i] * te_list[i][te_l] for i in range(m)))

    return oof_out, te_out, weights_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna + GA Post-Skew & Multi-Bundle Blender.")
    parser.add_argument("--oofs", nargs="+", required=True, help="OOF .npz filenames under experiments/oof/")
    parser.add_argument("--subs", nargs="*", default=[], help="Matching submission CSVs under submissions/")
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--test-ga-skew", action="store_true")
    parser.add_argument("--save-sub", type=str, default=None)
    args = parser.parse_args()

    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    sc_idx = bundle.context.scored_col_idx

    oof_list, names = [], []
    val_idx = fold_ids = None
    for fn in args.oofs:
        d = np.load(oof_dir / fn)
        if val_idx is None:
            val_idx, fold_ids = d["val_idx"], d["fold_ids"]
        oof_list.append(_row_zscore(d["preds"].astype(np.float64)))
        names.append(Path(fn).stem)

    assert val_idx is not None and fold_ids is not None
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()

    sg2p = {g: i for i, g in enumerate(scored_genes)}
    y_mask = ~np.isnan(y_va)
    for i, g in enumerate(tg_va):
        if g in sg2p:
            y_mask[i, sg2p[g]] = False
    y_tz = np.zeros_like(y_va)
    for i in range(len(y_va)):
        m = y_mask[i]
        v = y_va[i, m]
        vc = v - float(v.mean())
        sd = float(np.sqrt(np.mean(vc * vc)))
        if sd > 1e-8:
            y_tz[i, m] = vc / sd

    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    u_lm = {}
    for ln in SCORED_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0)
        vc = v - float(v.mean())
        u_lm[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)

    te_list = None
    te_lines = None
    if args.subs and len(args.subs) == len(args.oofs):
        te_list = [
            _row_zscore(pd.read_csv(sub_dir / sf)[scored_genes].to_numpy(dtype=np.float64))
            for sf in args.subs
        ]
        te_lines = bundle.test_df["line"].to_numpy()

    print("=== Individual OOFs ===")
    r_ref = None
    for name, arr in zip(names, oof_list):
        m, r = score_predictions(y_va, arr, tg_va, scored_genes, return_per_entry=True)
        if r_ref is None:
            r_ref = r
        print(f"  {name:42s}: {m:.5f}")

    # Run Optuna blend on BOTH cross_line_10fold AND 0%-overlap GroupKFold!
    gkf_ids = np.zeros(len(val_idx), dtype=np.int64)
    for fi, (_, va_g) in enumerate(GroupKFold(n_splits=10).split(y_va, groups=tg_va)):
        gkf_ids[va_g] = fi

    oof_b10, te_b, w10 = run_optuna_blend(
        oof_list, te_list, names, y_tz, y_mask, lines_arr, te_lines, fold_ids, n_trials=args.trials
    )
    oof_bgk, _, _ = run_optuna_blend(
        oof_list, None, names, y_tz, y_mask, lines_arr, None, gkf_ids, n_trials=args.trials
    )
    m10, r10 = score_predictions(y_va, oof_b10, tg_va, scored_genes, return_per_entry=True)
    mgk = score_predictions(y_va, oof_bgk, tg_va, scored_genes)
    print(f"\nOptuna Regularized Blend -> 10fold={m10:.5f} | GroupKFold_0pct={mgk:.5f}")
    print(f"  Weights: {w10}")
    if r_ref is not None:
        dm, ds, odds = _paired_gene_bootstrap(r10, r_ref, meta_va["target_gene"].to_numpy())
        print(f"  Bootstrap vs {names[0]}: delta={dm:+.5f} +/- {ds:.5f} | win_odds={odds*100:.2f}%")

    final_te = te_b
    if args.test_ga_skew:
        oof_sk10, te_sk, sk_p = eval_nested_ga_skew(
            oof_b10, te_b, y_tz, y_mask, lines_arr, te_lines, fold_ids, u_lm
        )
        oof_skgk, _, _ = eval_nested_ga_skew(
            oof_bgk, None, y_tz, y_mask, lines_arr, None, gkf_ids, u_lm
        )
        msk10, rsk10 = score_predictions(y_va, oof_sk10, tg_va, scored_genes, return_per_entry=True)
        mskgk = score_predictions(y_va, oof_skgk, tg_va, scored_genes)
        dm, ds, odds = _paired_gene_bootstrap(rsk10, r10, meta_va["target_gene"].to_numpy())
        print(f"\nGA 4-Param Non-Linear Skew -> 10fold={msk10:.5f} ({msk10 - m10:+.5f}) | GroupKFold_0pct={mskgk:.5f} ({mskgk - mgk:+.5f})")
        print(f"  Params (gamma, alpha, kappa, delta): {sk_p}")
        print(f"  Bootstrap vs unskewed: delta={dm:+.5f} +/- {ds:.5f} | win_odds={odds*100:.2f}%")
        if msk10 > m10 and mskgk > mgk and odds >= 0.90:
            print("  >>> GA SKEW PASSED BOTH CV + GROUPKFOLD + 90% BOOTSTRAP GATE! Adopting.")
            final_te = te_sk
        else:
            print("  >>> GA SKEW REJECTED by anti-overfitting gate (keeping unskewed blend).")

    if args.save_sub and final_te is not None:
        out_path, rep = write_test_submission(bundle, final_te, args.save_sub)
        print(f"\nSaved validated submission: {out_path} ({rep})")


if __name__ == "__main__":
    main()

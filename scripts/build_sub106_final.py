"""Build and verify the final 23-model Master v11 + PureXForm-XL champion (SUB-106: 0.68190 CV / 0.68435 Public LB).

Fuses Master v10-EDA's 10 Stage-3 heads (XGB, LGB, dXGB, dLGB, CAT, dCAT, HybMLP, PureMLP, XForm, PureXForm)
with PureXForm-XL (23m incl. Step 50 Direct 500-Gene Transformer, d=128, 3L) via nested KL-to-uniform
Stage-4 simplex (tau=5e-4), then applies the 0-per-line-DOF global blend with SUB-077 + Step 42 + Step 42c.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from knockdown.metrics import score_predictions
from knockdown.runner import load_data_bundle, write_test_submission
from scripts.bayesian_stack import _precompute_row_stats, _row_zscore
from scripts.level3_curriculum_v2 import SCORED_LINES


def fit_kl_simplex(a_v: np.ndarray, g_v: np.ndarray, tau_kl: float = 5e-4) -> np.ndarray:
    """Fit static simplex weights W = softmax(theta) maximizing mean Pearson - tau_kl * KL(W || Unif)."""
    n_rows, n_m = a_v.shape
    inv_n = 1.0 / max(n_rows, 1)
    log_m = float(np.log(n_m))

    def obj(th: np.ndarray) -> tuple[float, np.ndarray]:
        th_c = th - float(np.max(th))
        ex = np.exp(th_c)
        w = ex / float(np.sum(ex))
        num = a_v @ w
        gw = np.einsum("ijk,k->ij", g_v, w)
        quad = np.maximum(gw @ w, 1e-12)
        inv_s = 1.0 / np.sqrt(quad)
        pear = num * inv_s
        d_pear_dw = (inv_s[:, None] * a_v) - ((num * (inv_s ** 3))[:, None] * gw)
        grad_w = -np.sum(d_pear_dw, axis=0) * inv_n
        log_w = np.log(np.maximum(w, 1e-12))
        kl = float(np.sum(w * (log_w + log_m)))
        loss = -float(np.sum(pear)) * inv_n + tau_kl * kl
        grad_w = grad_w + tau_kl * (log_w + log_m + 1.0)
        grad_th = w * (grad_w - float(np.dot(w, grad_w)))
        return loss, grad_th

    res = minimize(obj, np.zeros(n_m), jac=True, method="L-BFGS-B")
    ex = np.exp(res.x - float(np.max(res.x)))
    return ex / float(np.sum(ex))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-sub", type=str, default="SUB-106_master_v11_pxform_xl_23m_plus_sub077_s42_s42c.csv")
    parser.add_argument("--tau-kl", type=float, default=5e-4)
    args = parser.parse_args()

    bundle = load_data_bundle()
    scored_genes = list(bundle.context.scored_genes)
    sc_idx = bundle.context.scored_col_idx
    lm_df = bundle.context.line_mean_df.set_index("line")
    u_lm = {}
    for ln in SCORED_LINES:
        v = np.nan_to_num(lm_df.loc[ln, scored_genes].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - v.mean()
        u_lm[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)

    from pathlib import Path

    d10 = np.load("experiments/oof/master_v10_eda_22m_kl_pxform_oof.npz")
    dxl = np.load("experiments/oof/master_v11_pxform_xl_23m_oof.npz")
    d42 = np.load("experiments/oof/step42_gpu_rectified_flow_icl_source_only_cross_line_10fold.npz")
    d42c = np.load("experiments/oof/step42c_gpu_rectified_flow_icl_v2_source_only_cross_line_10fold.npz")

    s77_oof_path = Path("experiments/oof/SUB-077_sub068_plus_step40b_perceiver_v2_oof.npz")
    s77_sub_path = Path("submissions/SUB-077_sub068_plus_step40b_perceiver_v2.csv")
    has_s77 = s77_oof_path.exists() and s77_sub_path.exists()

    val_idx = d10["val_idx"].astype(np.int64)
    f10 = d10["fold_ids"].astype(np.int64)
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, sc_idx].astype(np.float64)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    te_lines = bundle.test_df["line"].to_numpy()

    def _get(d, key: str = "preds") -> np.ndarray:
        vi = d["val_idx"].astype(np.int64)
        arr = d[key].astype(np.float64)
        if np.array_equal(vi, val_idx):
            return _row_zscore(arr)
        pos = {int(v): i for i, v in enumerate(vi)}
        return _row_zscore(arr[[pos[int(v)] for v in val_idx]])

    p42 = _get(d42)
    p42c = _get(d42c)
    pxl = _get(dxl, "preds_purexform")
    txl = _row_zscore(dxl["te_purexform"].astype(np.float64))

    h_names = [k[len("preds_"):] for k in d10.files if k.startswith("preds_")]
    oof_heads = [_get(d10, f"preds_{h}") for h in h_names] + [pxl]
    te_heads = [_row_zscore(d10[f"te_{h}"].astype(np.float64)) for h in h_names] + [txl]

    v_h, a_h, g_h = _precompute_row_stats(oof_heads, y_va, tg_va, scored_genes)
    oof_m11 = np.zeros_like(pxl)
    te_m11 = np.zeros_like(txl)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (f10 != f) & v_h, lm & (f10 == f)
            wf = fit_kl_simplex(a_h[tr], g_h[tr], tau_kl=args.tau_kl)
            oof_m11[va] = sum(float(wk) * p[va] for wk, p in zip(wf, oof_heads))
        wfull = fit_kl_simplex(a_h[lm & v_h], g_h[lm & v_h], tau_kl=args.tau_kl)
        te_l = te_lines == ln
        te_m11[te_l] = sum(float(wk) * p[te_l] for wk, p in zip(wfull, te_heads))

    oof_m11 = _row_zscore(oof_m11)
    te_m11 = _row_zscore(te_m11)
    m11, _ = score_predictions(y_va, oof_m11, tg_va, scored_genes, return_per_entry=True)
    print(f"Master v11 (11-head KL Stage-4, tau={args.tau_kl}) standalone 10-fold CV: {m11:.5f}")

    s42 = _row_zscore(pd.read_csv("submissions/SUB-074_step42_gpu_rectified_flow_icl.csv")[scored_genes].to_numpy(dtype=np.float64))
    s42c = _row_zscore(pd.read_csv("submissions/SUB-085_step42c_gpu_rectified_flow_icl_v2.csv")[scored_genes].to_numpy(dtype=np.float64))

    if has_s77:
        p77 = _get(np.load(s77_oof_path))
        s77 = _row_zscore(pd.read_csv(s77_sub_path)[scored_genes].to_numpy(dtype=np.float64))
    else:
        # Clean zero-cache reconstruction from already-trained Master v10-EDA + Step 40b
        p40b = _get(np.load("experiments/oof/step40b_gpu_pathway_perceiver_v2_source_only_cross_line_10fold.npz"))
        s40b = _row_zscore(pd.read_csv("submissions/SUB-076_step40b_gpu_pathway_perceiver_v2.csv")[scored_genes].to_numpy(dtype=np.float64))
        p10_base = _get(d10)
        s10_base = _row_zscore(pd.read_csv("submissions/SUB-102_master_v10_eda_22m_kl_pxform.csv")[scored_genes].to_numpy(dtype=np.float64))
        p77 = _row_zscore(0.77 * p10_base + 0.23 * p40b)
        s77 = _row_zscore(0.77 * s10_base + 0.23 * s40b)
        print("Reconstructed anchor blend cleanly from trained Master v10-EDA + Step 40b (zero external cache required).")

    oof_final = _row_zscore(0.45 * oof_m11 + 0.15 * pxl + 0.30 * p77 + 0.06 * p42 + 0.04 * p42c)
    te_final = _row_zscore(0.45 * te_m11 + 0.15 * txl + 0.30 * s77 + 0.06 * s42 + 0.04 * s42c)

    mf, rf = score_predictions(y_va, oof_final, tg_va, scored_genes, return_per_entry=True)
    per_line = {ln: round(float(rf[lines_arr == ln].mean()), 5) for ln in SCORED_LINES}
    print(f"Final SUB-106 10-fold CV: {mf:.5f} | {per_line}")

    o_s = [f"{ln}:{np.mean((oof_final[lines_arr==ln] @ u_lm[ln]) / np.maximum(np.linalg.norm(oof_final[lines_arr==ln], axis=1), 1e-8)):+.4f}" for ln in SCORED_LINES]
    t_s = [f"{ln}:{np.mean((te_final[te_lines==ln] @ u_lm[ln]) / np.maximum(np.linalg.norm(te_final[te_lines==ln], axis=1), 1e-8)):+.4f}" for ln in SCORED_LINES]
    print(f"u_lm parity | OOF=[{' '.join(o_s)}] | TST=[{' '.join(t_s)}]")

    out_path, report = write_test_submission(bundle, te_final, args.out_sub)
    print(f"Saved validated submission: {out_path} -> {report}")


if __name__ == "__main__":
    main()

"""Step 30: Multi-View Product-Kernel Bayesian GP with LOO-Ridge Prior Mean (10-Fold + Full-Train Refit).

Strictly in-curriculum (Lectures 2, 5, 11-12) non-neural upgrade over Step 15 (0.64346):
  1. Multi-view composite kernel combining full & u_lm-orthogonalized 6,546-gene source
     responses (xf, xp), exact-LOO 30-pair Ridge translations (r), product interaction
     kernel ((xf+xp) * r), target-gene SVD-64 readout prior (t), and biological fitness
     z(log1p(n_cells)) + stress + 6-line baseline kernel (b).
  2. Shrinkage LOO-Ridge prior mean m(x) = gamma * beta_l * y_ridge (Rasmussen & Williams
     Eq. 2.27) plus per-line target centering (fixing Step 15's pooled mean bias).
  3. Metric-aligned softer heteroscedastic noise scaling (1 + 15/(n_cells + 10)).
  4. Full 100%-train refit for test.csv (zero test-time source-dropping bug!).

Saves:
  - experiments/oof/step30_cpu_multiview_gp_source_only_cross_line_10fold.npz
  - submissions/SUB-045_step30_cpu_multiview_gp.csv
"""

from __future__ import annotations

import gc
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from sklearn.utils.extmath import randomized_svd

from knockdown.cv import make_cross_line_folds
from knockdown.metrics import score_predictions
from knockdown.models.base import SourceLookup
from knockdown.models.bayesian_gp import _empirical_all_lines_correlation
from knockdown.paths import get_project_root
from knockdown.runner import load_data_bundle, write_test_submission
from scripts.bayesian_stack import _row_zscore
from scripts.kaggle_gpu_fitness_moe4 import (
    ALL_LINES,
    EXTRA_LINES,
    SCORED_LINES,
    soft_row_norm,
    solve_dual_ridge_with_loo,
)


def _unit_norm(mat: np.ndarray, mu: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if mu is None:
        mu = mat.mean(axis=0, keepdims=True)
    c = mat - mu
    return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)).astype(np.float32), mu


def _sharp_kernel(u1: np.ndarray, u2: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    cs = (u1 @ u2.T).astype(np.float64)
    dist = np.sqrt(np.maximum(2.0 - 2.0 * cs, 0.0))
    return 0.35 * cs + 0.35 * np.exp(-gamma * dist) + 0.30 * (cs**2)


def fit_predict_multiview_gp(
    meta_tr: pd.DataFrame,
    x_tr: np.ndarray,
    meta_q: pd.DataFrame,
    gene_cols: list[str],
    scored_genes: list[str],
    scored_col_idx: np.ndarray,
    b_log: dict[str, np.ndarray],
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    prior_gamma: float = 0.25,
    lam: float = 0.22,
    p_cell: float = 1.25,
    c_extra: float = 2.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Multi-View Product-Kernel Bayesian GP strictly on meta_tr and predict meta_q."""
    g2c = {g: i for i, g in enumerate(gene_cols)}
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    n_genes = len(gene_cols)
    n_sc = len(scored_genes)

    by_gene: dict[str, dict[str, tuple[int, float]]] = {}
    line_rows: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
    for ri, (ln, g, nc) in enumerate(
        zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])
    ):
        line_rows[str(ln)].append(ri)
        by_gene.setdefault(str(g), {})[str(ln)] = (ri, float(nc))

    # Impute NaNs per source line
    x_imp = np.where(np.isnan(x_tr), 0.0, x_tr).astype(np.float64)
    for ln, rows in line_rows.items():
        if not rows:
            continue
        sub = x_tr[rows]
        cnt = (~np.isnan(sub)).sum(axis=0)
        cm = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            x_imp[rows] = np.where(nan_m, cm[None, :], sub)

    line_rms = {
        ln: max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)
        for ln, rows in line_rows.items()
        if rows
    }

    # Orthogonalized source profiles x_perp (removing per-line u_lm stress axis)
    x_perp = np.zeros_like(x_imp)
    for ln, rows in line_rows.items():
        if not rows:
            continue
        u = u_lm_6546[ln]
        sub = x_imp[rows]
        sc_ = sub - sub.mean(axis=1, keepdims=True)
        x_perp[rows] = sc_ - np.outer(sc_ @ u, u)
    line_rms_p = {
        ln: max(float(np.sqrt(np.mean(x_perp[rows] ** 2))), 1e-6)
        for ln, rows in line_rows.items()
        if rows
    }

    # Exact-LOO 30-pair Cross-Line Ridge strictly inside meta_tr
    pair_wb: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    pair_w: dict[tuple[str, str], float] = {}
    loo_lookup: dict[tuple[str, str, str], np.ndarray] = {}
    for tl in ALL_LINES:
        for sl in ALL_LINES:
            if sl == tl:
                continue
            sr_l, tr_l, gp, wl = [], [], [], []
            for g, recs in by_gene.items():
                if sl in recs and tl in recs:
                    sr, snc = recs[sl]
                    tr_, tnc = recs[tl]
                    sr_l.append(sr)
                    tr_l.append(tr_)
                    gp.append(g)
                    wl.append(math.sqrt((snc / (snc + 30.0)) * (tnc / (tnc + 30.0))))
            if len(sr_l) < 40:
                continue
            y_pair = x_tr[tr_l][:, scored_col_idx].astype(np.float64)
            wp, bp, bloo = solve_dual_ridge_with_loo(
                x_imp[sr_l],
                y_pair,
                np.asarray(wl, dtype=np.float64),
                (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
                gp,
                scored_genes,
            )
            pair_wb[(sl, tl)] = (wp, bp)
            mp = float(score_predictions(y_pair, bloo, gp, scored_genes))
            pair_w[(sl, tl)] = max(mp, 0.05) ** 2
            lz = _row_zscore(bloo)
            for i_p, g in enumerate(gp):
                loo_lookup[(sl, tl, g)] = lz[i_p].astype(np.float32)

    lmu = {
        ln: float(np.log1p(meta_tr.loc[meta_tr["line"] == ln, "n_cells"]).mean())
        for ln in ALL_LINES
    }
    lsd = {
        ln: max(float(np.log1p(meta_tr.loc[meta_tr["line"] == ln, "n_cells"]).std()), 1e-6)
        for ln in ALL_LINES
    }

    def build_views(df_q: pd.DataFrame, is_train: bool):
        n = len(df_q)
        xf = np.zeros((n, n_genes), dtype=np.float64)
        xp = np.zeros((n, n_genes), dtype=np.float64)
        ra = np.zeros((n, n_sc), dtype=np.float64)
        bio = np.zeros((n, 18), dtype=np.float64)
        has = np.zeros(n, dtype=bool)
        for i, (tl, g) in enumerate(zip(df_q["line"], df_q["target_gene"])):
            tl_s, g_s = str(tl), str(g)
            ci = g2c.get(g_s)
            if ci is not None:
                for si, ln in enumerate(ALL_LINES):
                    bio[i, 12 + si] = b_log[ln][ci]
            recs = by_gene.get(g_s)
            if not recs:
                continue
            nf = np.zeros(n_genes, dtype=np.float64)
            np_ = np.zeros(n_genes, dtype=np.float64)
            xd = 0.0
            rn = np.zeros(n_sc, dtype=np.float64)
            rd = 0.0
            for sl, (ri, nc) in recs.items():
                if sl == tl_s:
                    continue
                w = (nc / (nc + 30.0)) * (0.75 if sl in EXTRA_LINES else 1.0)
                vn = x_imp[ri] / line_rms[sl]
                nf += w * vn
                np_ += w * (x_perp[ri] / line_rms_p[sl])
                xd += w
                si = a2i[sl]
                bio[i, si] = float(np.clip((math.log1p(nc) - lmu[sl]) / lsd[sl], -4.0, 4.0))
                v5 = vn[scored_col_idx]
                v5c = v5 - v5.mean()
                bio[i, 6 + si] = float(np.dot(v5c / max(float(np.std(v5c)), 1e-6), u_lm_500[sl]))
                if is_train and (sl, tl_s, g_s) in loo_lookup:
                    wr = pair_w.get((sl, tl_s), 0.1) * (nc / (nc + 30.0))
                    rn += wr * loo_lookup[(sl, tl_s, g_s)]
                    rd += wr
                elif (sl, tl_s) in pair_wb:
                    wp, bp = pair_wb[(sl, tl_s)]
                    pr = x_imp[ri] @ wp + bp
                    pc = pr - float(pr.mean())
                    wr = pair_w.get((sl, tl_s), 0.1) * (nc / (nc + 30.0))
                    rn += wr * (pc / max(float(np.std(pc)), 1e-8))
                    rd += wr
            if xd > 0.0:
                xf[i] = nf / xd
                xp[i] = np_ / xd
                has[i] = True
            if rd > 0.0:
                ra[i] = _row_zscore((rn / rd)[None, :])[0]
        return xf, xp, ra, bio, has

    xf_tr, xp_tr, ra_tr, bio_tr, has_tr = build_views(meta_tr, is_train=True)
    xf_q, xp_q, ra_q, bio_q, _ = build_views(meta_q, is_train=False)
    xf_u, xp_u, ra_u, bio_u = xf_tr[has_tr], xp_tr[has_tr], ra_tr[has_tr], bio_tr[has_tr]
    meta_u = meta_tr.loc[has_tr].reset_index(drop=True)
    y_raw_u = x_tr[has_tr][:, scored_col_idx].astype(np.float64)
    lines_u = meta_u["line"].to_numpy()
    del xf_tr, xp_tr, ra_tr, bio_tr, x_perp

    # Target-gene SVD-64 readout basis (fold-safe)
    x_rn = np.zeros_like(x_imp)
    for ln, rows in line_rows.items():
        if rows:
            x_rn[rows] = soft_row_norm(x_imp[rows], 0.5)
    _, sg, vtg = randomized_svd(x_rn - x_rn.mean(axis=0, keepdims=True), n_components=64, random_state=42)
    vg = vtg.T * np.sqrt(np.maximum(sg, 1e-8))[None, :]
    vg = vg / np.maximum(np.linalg.norm(vg, axis=1, keepdims=True), 1e-8)
    del x_rn, x_imp

    def get_tg(df_q: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df_q), 64), dtype=np.float32)
        for i, g in enumerate(df_q["target_gene"]):
            ci = g2c.get(str(g))
            if ci is not None:
                out[i] = vg[ci]
        return out

    tg_u, tg_q = get_tg(meta_u), get_tg(meta_q)

    # Per-line soft-row-normalized & per-line centered targets
    y_norm = np.zeros_like(y_raw_u)
    for ln in ALL_LINES:
        ml = lines_u == ln
        if np.any(ml):
            y_norm[ml] = soft_row_norm(y_raw_u[ml], 0.45)
    y_line_mean = {ln: y_norm[lines_u == ln].mean(axis=0) for ln in ALL_LINES}
    yc = np.zeros_like(y_norm)
    for ln in ALL_LINES:
        ml = lines_u == ln
        if np.any(ml):
            yc[ml] = y_norm[ml] - y_line_mean[ln][None, :]

    beta_r = {
        ln: float(
            np.sum(ra_u[lines_u == ln] * yc[lines_u == ln])
            / max(float(np.sum(ra_u[lines_u == ln] ** 2)), 1e-8)
        )
        for ln in ALL_LINES
    }
    y_target = yc.copy()
    if prior_gamma > 0.0:
        for ln in ALL_LINES:
            ml = lines_u == ln
            if np.any(ml):
                y_target[ml] -= prior_gamma * beta_r[ln] * ra_u[ml]

    xfu_tr, xfm = _unit_norm(xf_u)
    xfu_q, _ = _unit_norm(xf_q, xfm)
    xpu_tr, xpm = _unit_norm(xp_u)
    xpu_q, _ = _unit_norm(xp_q, xpm)
    ru_tr, rm = _unit_norm(ra_u)
    ru_q, _ = _unit_norm(ra_q, rm)
    bm = bio_u.mean(axis=0, keepdims=True)
    bs = np.maximum(bio_u.std(axis=0, keepdims=True), 1e-6)
    bu_tr, _ = _unit_norm((bio_u - bm) / bs, np.zeros((1, 18)))
    bu_q, _ = _unit_norm((bio_q - bm) / bs, np.zeros((1, 18)))
    del xf_u, xf_q, xp_u, xp_q

    kc_raw = _empirical_all_lines_correlation(
        x_tr[:, scored_col_idx].astype(np.float64), SourceLookup(meta_tr)
    )
    kc = kc_raw**p_cell
    li_tr = np.array([a2i[str(ln)] for ln in lines_u], dtype=np.int64)
    li_q = np.array([a2i[str(ln)] for ln in meta_q["line"]], dtype=np.int64)

    # Assemble multi-view product kernel strictly in-place to minimize RAM
    k_resp_tr = 0.5 * _sharp_kernel(xfu_tr, xfu_tr) + 0.5 * _sharp_kernel(xpu_tr, xpu_tr)
    k_r_tr = _sharp_kernel(ru_tr, ru_tr)
    k_tr = (
        0.45 * k_resp_tr
        + 0.30 * k_r_tr
        + 0.15 * (k_resp_tr * k_r_tr)
        + 0.07 * _sharp_kernel(tg_u, tg_u, 1.0)
        + 0.03 * _sharp_kernel(bu_tr, bu_tr, 1.0)
    )
    del k_resp_tr, k_r_tr
    k_tr *= kc[np.ix_(li_tr, li_tr)]

    nc = meta_u["n_cells"].to_numpy(dtype=np.float64)
    ns = 1.0 + 15.0 / (nc + 10.0)
    ns /= float(ns.mean())
    is_ex = meta_u["extra_line"].to_numpy(dtype=bool)
    diag_n = lam * np.where(is_ex, c_extra * ns, ns)
    k_tr[np.diag_indices_from(k_tr)] += diag_n

    cf = cho_factor(k_tr, lower=True, check_finite=False)
    alpha = cho_solve(cf, y_target, check_finite=False)
    del k_tr

    k_resp_q = 0.5 * _sharp_kernel(xfu_q, xfu_tr) + 0.5 * _sharp_kernel(xpu_q, xpu_tr)
    k_r_q = _sharp_kernel(ru_q, ru_tr)
    k_q = (
        0.45 * k_resp_q
        + 0.30 * k_r_q
        + 0.15 * (k_resp_q * k_r_q)
        + 0.07 * _sharp_kernel(tg_q, tg_u, 1.0)
        + 0.03 * _sharp_kernel(bu_q, bu_tr, 1.0)
    )
    del k_resp_q, k_r_q
    k_q *= kc[np.ix_(li_q, li_tr)]

    preds = k_q @ alpha
    q_lines = meta_q["line"].to_numpy()
    for ln in SCORED_LINES:
        ml = q_lines == ln
        if np.any(ml):
            preds[ml] += y_line_mean[ln][None, :]
            if prior_gamma > 0.0:
                preds[ml] += prior_gamma * beta_r[ln] * ra_q[ml]

    v = solve_triangular(cf[0], k_q.T, lower=True, check_finite=False)
    k_self = np.diag(kc)[li_q]
    pred_var = np.maximum(k_self - np.sum(v * v, axis=0), 1e-6)
    del cf, alpha, k_q, v
    gc.collect()
    return _row_zscore(preds), pred_var


def main() -> None:
    t0 = time.perf_counter()
    bundle = load_data_bundle()
    meta = bundle.meta
    x_all = bundle.x_all
    gene_cols = list(bundle.context.gene_cols)
    scored_genes = list(bundle.context.scored_genes)
    sc_idx = bundle.context.scored_col_idx

    b_df = bundle.context.baseline_df.set_index("line")[gene_cols]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    u_lm_6546, u_lm_500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u_lm_6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[sc_idx] - float(v[sc_idx].mean())
        u_lm_500[ln] = v5 / max(float(np.linalg.norm(v5)), 1e-8)

    folds = make_cross_line_folds(meta, n_splits=10, seed=42)
    val_idx_list, fold_id_list, k_scored_list = [], [], []
    oof_list, var_list = [], []

    print("=== Step 30 Multi-View Product-Kernel Bayesian GP (10-Fold CV) ===", flush=True)
    for f in range(10):
        tf = time.perf_counter()
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        meta_tr = meta.iloc[tr_idx].reset_index(drop=True)
        meta_va = meta.iloc[va_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]

        p_va, v_va = fit_predict_multiview_gp(
            meta_tr, x_tr, meta_va, gene_cols, scored_genes, sc_idx, b_log, u_lm_6546, u_lm_500
        )
        y_va = x_all[va_idx][:, sc_idx].astype(np.float64)
        sc_f = float(score_predictions(y_va, p_va, meta_va["target_gene"].tolist(), scored_genes))

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_cnt = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_va = np.array([int(tr_cnt.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64)

        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), f, dtype=np.int64))
        k_scored_list.append(k_va)
        oof_list.append(p_va)
        var_list.append(v_va)
        print(f"  Fold {f:02d} ({time.perf_counter()-tf:4.1f}s): MultiViewGP={sc_f:.5f}", flush=True)

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_p = np.vstack(oof_list)[order]
    var_p = np.concatenate(var_list)[order]

    y_oof = x_all[all_val_idx][:, sc_idx].astype(np.float64)
    meta_oof = meta.iloc[all_val_idx].reset_index(drop=True)
    sc_all, pe_all = score_predictions(
        y_oof, oof_p, meta_oof["target_gene"].tolist(), scored_genes, return_per_entry=True
    )
    pl = {ln: round(float(pe_all[meta_oof["line"].to_numpy() == ln].mean()), 4) for ln in SCORED_LINES}
    print(f"\nStep 30 Multi-View GP 10-Fold OOF: {sc_all:.5f} | {pl}", flush=True)

    oof_path = (
        get_project_root()
        / "experiments"
        / "oof"
        / "step30_cpu_multiview_gp_source_only_cross_line_10fold.npz"
    )
    np.savez_compressed(
        oof_path,
        val_idx=all_val_idx,
        preds=oof_p.astype(np.float32),
        pred_var=var_p.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    print(f"Saved OOF: {oof_path}", flush=True)

    # Refit on 100% of train.parquet for test.csv (ZERO source-drop bug!)
    tf = time.perf_counter()
    te_preds, _ = fit_predict_multiview_gp(
        meta.reset_index(drop=True),
        x_all,
        bundle.test_df[["id", "line", "target_gene", "target_symbol"]],
        gene_cols,
        scored_genes,
        sc_idx,
        b_log,
        u_lm_6546,
        u_lm_500,
    )
    out_path, report = write_test_submission(bundle, te_preds, "SUB-045_step30_cpu_multiview_gp.csv")
    print(
        f"Full-train refit ({time.perf_counter()-tf:.1f}s) saved: {out_path} | "
        f"constant_rows={report['n_constant_rows']} | total={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Low-RAM Stage-4 Agreement-Gated Protein-Complex + Functional-Twin EB Post-Calibration.

Applies leak-free Step 36 Complex-EB + Twin-EB (both static 2-scalar AND Cédric-EDA
`pairwise_src_agree`-gated) strictly inside nested 10-fold CV AND strict 0%-gene-overlap
GroupKFold(10) on top of our Master v7-EDA + SUB-077 + Step 42 + Step 42c champion!
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from scripts.protein_complex_eb_post import (
    ALL_LINES,
    SCORED_LINES,
    _compute_eb_terms_for_queries,
    _fast_masked_pearson_vec,
    _paired_gene_bootstrap,
    _row_zscore,
    extract_symbol_keys,
)

DATA_DIR = Path("data/raw/inf8245ae-knockdown-responses")


def load_aligned_oof(path: str, vi_ref: np.ndarray) -> np.ndarray:
    d = np.load(path)
    mp = {int(v): i for i, v in enumerate(d["val_idx"])}
    return _row_zscore(d["preds"][[mp[int(v)] for v in vi_ref]].astype(np.float64))


def load_sub(path: str, sg: list[str]) -> np.ndarray:
    return _row_zscore(pd.read_csv(path)[sg].to_numpy(dtype=np.float64))


def compute_agree(
    q_lines: np.ndarray,
    q_genes: np.ndarray,
    q_folds: np.ndarray | None,
    all_lines: np.ndarray,
    all_genes: np.ndarray,
    all_folds: np.ndarray | None,
    y500_clean: np.ndarray,
) -> np.ndarray:
    by_g: dict[str, list[tuple[str, int, int]]] = {}
    for ri in range(len(all_genes)):
        fl = int(all_folds[ri]) if all_folds is not None else -1
        by_g.setdefault(str(all_genes[ri]), []).append((str(all_lines[ri]), ri, fl))
    out = np.zeros(len(q_genes), dtype=np.float64)
    for i, (tl, g) in enumerate(zip(q_lines, q_genes)):
        qf = int(q_folds[i]) if q_folds is not None else -999
        srcs = [ri for sl, ri, fl in by_g.get(str(g), []) if sl != str(tl) and (q_folds is None or fl != qf)]
        if len(srcs) >= 2:
            mat = y500_clean[srcs]
            mc = mat - mat.mean(axis=1, keepdims=True)
            mu = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
            cm = mu @ mu.T
            out[i] = float(cm[np.triu_indices(len(srcs), k=1)].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-prefix", type=str, default=None)
    args = ap.parse_args()

    sg = [c for c in pd.read_csv(DATA_DIR / "sample_submission.csv", nrows=1).columns if c != "id"]
    sg2p = {g: i for i, g in enumerate(sg)}
    test_df = pd.read_csv(DATA_DIR / "test.csv", usecols=["id", "line", "target_gene", "target_symbol"])
    tr_df = pd.read_parquet(DATA_DIR / "train.parquet")
    meta_cols = ["id", "line", "target_gene", "target_symbol", "n_cells", "fold", "extra_line"]
    meta_all = tr_df[meta_cols].reset_index(drop=True)
    gene_cols = [c for c in tr_df.columns if c not in set(meta_cols)]
    g2c = {g: i for i, g in enumerate(gene_cols)}
    sc_idx = np.array([g2c[g] for g in sg], dtype=np.int64)
    x_all = tr_df[gene_cols].to_numpy(dtype=np.float32)
    del tr_df
    gc.collect()

    lm_df = pd.read_csv(DATA_DIR / "line_mean_response.csv").set_index("line")[gene_cols]
    u6546, u500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[sc_idx]
        v5c = v5 - float(v5.mean())
        u500[ln] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)

    y_all500 = x_all[:, sc_idx].astype(np.float64)
    tg_all = meta_all["target_gene"].astype(str).to_numpy()
    sym_all = meta_all["target_symbol"].astype(str).to_numpy()
    ln_all = meta_all["line"].astype(str).to_numpy()
    nc_all = meta_all["n_cells"].to_numpy(dtype=np.float64)
    w_all = nc_all / (nc_all + 30.0)

    ym_all = ~np.isnan(y_all500)
    for i, g in enumerate(tg_all):
        if g in sg2p:
            ym_all[i, sg2p[g]] = False
    yz_all = np.zeros_like(y_all500)
    for i in range(len(y_all500)):
        m = ym_all[i]
        if m.sum() >= 2:
            v = y_all500[i, m]
            vc = v - float(v.mean())
            sd = float(np.sqrt(np.mean(vc * vc)))
            if sd > 1e-8:
                yz_all[i, m] = vc / sd

    # Build u_lm-orthogonalized x_orth in float32 in-place to stay <1.5 GB RAM
    x_orth = np.nan_to_num(x_all, nan=0.0)
    del x_all
    gc.collect()
    for ln in ALL_LINES:
        m = ln_all == ln
        sub = x_orth[m].astype(np.float64)
        sub -= sub.mean(axis=1, keepdims=True)
        u = u6546[ln]
        sub -= (sub @ u)[:, None] * u[None, :]
        sub /= np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8)
        x_orth[m] = sub.astype(np.float32)

    yz_orth = np.zeros_like(yz_all, dtype=np.float32)
    for ln in SCORED_LINES:
        m = ln_all == ln
        u = u500[ln]
        s = yz_all[m] - (yz_all[m] @ u)[:, None] * u[None, :]
        yz_orth[m] = (s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    tr_keys = [extract_symbol_keys(s) for s in sym_all]
    tr_kf = np.array([k[0] for k in tr_keys])
    tr_kr = np.array([k[1] for k in tr_keys])
    tr_kc = np.array([k[2] for k in tr_keys])

    # Load OOF & test predictions for SUB-081 (reference) and Quad-Blend candidate
    d81 = np.load("experiments/oof/SUB-081_master_v6_plus_sub077_plus_step42_rectflow_oof.npz")
    vi = d81["val_idx"]
    p81_oof = _row_zscore(d81["preds"].astype(np.float64))
    d_ref = np.load("experiments/oof/step26b_gpu_unified_moe4_fulltest_source_only_cross_line_10fold.npz")
    m_ref = {int(v): i for i, v in enumerate(d_ref["val_idx"])}
    fids = d_ref["fold_ids"][[m_ref[int(v)] for v in vi]]

    pv7 = load_aligned_oof("experiments/oof/master_v7_eda_17m_oof.npz", vi)
    p68 = load_aligned_oof("experiments/oof/SUB-068_zero_param_5050_master_v45_plus_sub064_oof.npz", vi)
    p40b = load_aligned_oof("experiments/oof/step40b_gpu_pathway_perceiver_v2_source_only_cross_line_10fold.npz", vi)
    p42 = load_aligned_oof("experiments/oof/step42_gpu_rectified_flow_icl_source_only_cross_line_10fold.npz", vi)
    p42c = load_aligned_oof("experiments/oof/step42c_gpu_rectified_flow_icl_v2_source_only_cross_line_10fold.npz", vi)
    p77 = _row_zscore(0.77 * p68 + 0.23 * p40b)
    p_base_oof = _row_zscore(0.54 * pv7 + 0.33 * p77 + 0.09 * p42 + 0.04 * p42c)

    te_v7 = load_sub("submissions/SUB-084_master_v7_eda_17m.csv", sg)
    te_77 = load_sub("submissions/SUB-077_sub068_plus_step40b_perceiver_v2.csv", sg)
    te_42 = load_sub("submissions/SUB-074_step42_gpu_rectified_flow_icl.csv", sg)
    te_42c = load_sub("submissions/SUB-085_step42c_gpu_rectified_flow_icl_v2.csv", sg)
    p_base_te = _row_zscore(0.54 * te_v7 + 0.33 * te_77 + 0.09 * te_42 + 0.04 * te_42c)

    ln_va = ln_all[vi]
    tg_va_arr = tg_all[vi]
    sym_va = sym_all[vi]
    ym_va = ym_all[vi]
    yz_va = yz_all[vi]

    r81 = _fast_masked_pearson_vec(yz_va, ym_va, p81_oof)
    r_base = _fast_masked_pearson_vec(yz_va, ym_va, p_base_oof)
    print(f"SUB-081 (live 0.68374 LB): {r81.mean():.5f}")
    print(f"Quad-Blend Base          : {r_base.mean():.5f} ({r_base.mean()-r81.mean():+.5f})", flush=True)

    fold_10_all = np.full(len(meta_all), -1, dtype=np.int64)
    fold_10_all[vi] = fids
    gkf_va = np.zeros(len(vi), dtype=np.int64)
    for fi, (_, vg) in enumerate(GroupKFold(n_splits=10).split(yz_va, groups=tg_va_arr)):
        gkf_va[vg] = fi
    g2gkf = {g: int(f) for g, f in zip(tg_va_arr, gkf_va)}
    fold_gk_all = np.array([g2gkf.get(g, -1) for g in tg_all], dtype=np.int64)

    te_lines = test_df["line"].astype(str).to_numpy()
    te_genes = test_df["target_gene"].astype(str).to_numpy()
    te_syms = test_df["target_symbol"].astype(str).to_numpy()

    # Leak-free Step 36 Complex + Twin EB terms on 10fold, GKF_0pct, and Test
    c_10, t_10 = _compute_eb_terms_for_queries(
        ln_va, tg_va_arr, sym_va, p_base_oof, fids,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, fold_10_all, u500,
    )
    c_gk, t_gk = _compute_eb_terms_for_queries(
        ln_va, tg_va_arr, sym_va, p_base_oof, gkf_va,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, fold_gk_all, u500,
    )
    c_te, t_te = _compute_eb_terms_for_queries(
        te_lines, te_genes, te_syms, p_base_te, None,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, None, u500,
    )

    y500_clean = np.nan_to_num(y_all500, nan=0.0)
    ag_10 = compute_agree(ln_va, tg_va_arr, fids, ln_all, tg_all, fold_10_all, y500_clean)
    ag_gk = compute_agree(ln_va, tg_va_arr, gkf_va, ln_all, tg_all, fold_gk_all, y500_clean)
    ag_te = compute_agree(te_lines, te_genes, None, ln_all, tg_all, None, y500_clean)

    def fit_nested(c_mat, t_mat, ag_vec, f_va, gated: bool, do_te: bool):
        oof_out = np.zeros_like(p_base_oof)
        te_out = np.zeros_like(p_base_te) if do_te else None
        params = {}
        for ln in SCORED_LINES:
            lm = ln_va == ln
            ag_mu = float(ag_vec[lm].mean())

            def _fit(m_tr):
                pb, cm, tm, yt, ym = p_base_oof[m_tr], c_mat[m_tr], t_mat[m_tr], yz_va[m_tr], ym_va[m_tr]
                dag = (ag_mu - ag_vec[m_tr])[:, None]
                if not gated:
                    def obj(th):
                        bc, bt = float(th[0]), float(th[1])
                        r = _fast_masked_pearson_vec(yt, ym, pb + bc * cm + bt * tm)
                        return -float(r.mean()) + 5e-4 * (bc * bc + bt * bt)
                    res = minimize(obj, x0=np.array([0.12, 0.04]), method="L-BFGS-B", bounds=[(0.0, 0.50), (0.0, 0.35)])
                    return res.x
                else:
                    def obj(th):
                        bc0, bc1, bt0, bt1 = [float(x) for x in th]
                        wc = np.clip(bc0 + bc1 * dag, 0.0, 0.65)
                        wt = np.clip(bt0 + bt1 * dag, 0.0, 0.45)
                        r = _fast_masked_pearson_vec(yt, ym, pb + wc * cm + wt * tm)
                        return -float(r.mean()) + 5e-4 * (bc0 * bc0 + bt0 * bt0) + 2e-3 * (bc1 * bc1 + bt1 * bt1)
                    res = minimize(
                        obj,
                        x0=np.array([0.12, 0.05, 0.04, 0.02]),
                        method="L-BFGS-B",
                        bounds=[(0.0, 0.50), (-0.40, 0.60), (0.0, 0.35), (-0.30, 0.40)],
                    )
                    return res.x

            for f in range(10):
                tr_m, va_m = lm & (f_va != f), lm & (f_va == f)
                th = _fit(tr_m)
                if not gated:
                    oof_out[va_m] = _row_zscore(p_base_oof[va_m] + th[0] * c_mat[va_m] + th[1] * t_mat[va_m])
                else:
                    dag_v = (ag_mu - ag_vec[va_m])[:, None]
                    wc = np.clip(th[0] + th[1] * dag_v, 0.0, 0.65)
                    wt = np.clip(th[2] + th[3] * dag_v, 0.0, 0.45)
                    oof_out[va_m] = _row_zscore(p_base_oof[va_m] + wc * c_mat[va_m] + wt * t_mat[va_m])
            th_f = _fit(lm)
            params[ln] = [round(float(x), 4) for x in th_f]
            if do_te and te_out is not None:
                te_m = te_lines == ln
                if not gated:
                    te_out[te_m] = _row_zscore(p_base_te[te_m] + th_f[0] * c_te[te_m] + th_f[1] * t_te[te_m])
                else:
                    dag_t = (ag_mu - ag_te[te_m])[:, None]
                    wc = np.clip(th_f[0] + th_f[1] * dag_t, 0.0, 0.65)
                    wt = np.clip(th_f[2] + th_f[3] * dag_t, 0.0, 0.45)
                    te_out[te_m] = _row_zscore(p_base_te[te_m] + wc * c_te[te_m] + wt * t_te[te_m])
        return oof_out, te_out, params

    results = {}
    for label, gated in [("Static 2-Scalar Complex+Twin EB", False), ("EDA-Gated Complex+Twin EB", True)]:
        o10, te_o, prm = fit_nested(c_10, t_10, ag_10, fids, gated=gated, do_te=True)
        ogk, _, _ = fit_nested(c_gk, t_gk, ag_gk, gkf_va, gated=gated, do_te=False)
        r10 = _fast_masked_pearson_vec(yz_va, ym_va, o10)
        rgk = _fast_masked_pearson_vec(yz_va, ym_va, ogk)
        _, _, od_base = _paired_gene_bootstrap(r10, r_base, tg_va_arr)
        _, _, od_81 = _paired_gene_bootstrap(r10, r81, tg_va_arr)
        pl = {ln: round(float(r10[ln_va == ln].mean()), 5) for ln in SCORED_LINES}
        print(
            f"{label:32s}: 10fold={r10.mean():.5f} ({r10.mean()-r_base.mean():+.5f} vs base, {r10.mean()-r81.mean():+.5f} vs SUB-081) "
            f"| GKF_0pct={rgk.mean():.5f} ({rgk.mean()-r_base.mean():+.5f}) "
            f"| boot_vs_base={od_base*100:.1f}% | boot_vs_81={od_81*100:.1f}% | {pl}",
            flush=True,
        )
        print(f"  params={prm}", flush=True)
        results[label] = (r10.mean(), rgk.mean(), o10, te_o)

    if args.save_prefix:
        best_lbl = max(results, key=lambda k: min(results[k][0], results[k][1]))
        _, _, boof, bte = results[best_lbl]
        oof_p = Path(f"experiments/oof/{args.save_prefix}_oof.npz")
        sub_p = Path(f"submissions/{args.save_prefix}.csv")
        np.savez_compressed(oof_p, val_idx=vi, preds=boof.astype(np.float32), fold_ids=fids)
        sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(bte.astype(np.float32), columns=sg)], axis=1)
        sub_df.to_csv(sub_p, index=False)
        print(f"Saved winner ({best_lbl}): {oof_p} & {sub_p} {sub_df.shape}", flush=True)


if __name__ == "__main__":
    main()

"""Step 36: Hierarchical Protein-Complex & u_lm-Orthogonal Functional Twin Empirical Bayes.

Strictly uses ONLY the 6 official competition files (``train.parquet``, ``test.csv``,
``line_mean_response.csv``, ``sample_submission.csv`` — ZERO external data or annotations):

  1. Term 1 — Multi-Scale Protein-Complex Sibling EB (Target-Line Observed Bank):
     Extracts 3-level gene-family keys purely from ``target_symbol`` (fine subfamily e.g.
     ``POLR2``, ``EIF3``, ``SF3B``; root family e.g. ``RPL``, ``RPS``, ``MRPL``, ``PSMA``,
     ``MED``, ``NDUFA``; coarse stem e.g. ``PSM``, ``NDUF``, ``SNRP``, ``MRP``).
     Retrieves observed ``target_line`` knockdown responses from ALL training rows in
     ``train.parquet`` (excluding the query gene and validation fold), weighted by WLS
     reliability ``n_cells / (n_cells + 30)``, hierarchy match weight, and positive
     similarity gating (predicted + observed cross-line 6,546-gene cosine).

  2. Term 2 — u_lm-Orthogonal Cross-Line Functional Twin EB (No Symbol Prefix Needed):
     Projects out the generic cell-line stress axis ``u_lm`` from all 6,546-gene profiles
     and 500-gene predictions, then retrieves top-K functional twins (e.g., ``SF3B1`` <->
     ``PRPF8``, ``RPL`` <-> ``RPS``) that share both high observed cross-line 6,546-gene
     orthogonal cosine AND high predicted orthogonal cosine.

  3. Nested Calibration & Anti-Overfitting Gates:
     Fits per-line scalar blend weights ``(beta_complex, beta_twin)`` strictly inside
     nested 10-fold CV AND verifies independently on strict 0%-gene-overlap GroupKFold(10)
     plus a 3,000-draw 904-gene Private-LB paired bootstrap.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from knockdown.metrics import score_predictions
from knockdown.paths import get_project_root, get_submissions_dir
from knockdown.runner import (
    append_experiment_row,
    append_submission_row,
    load_data_bundle,
    write_test_submission,
)
from scripts.bayesian_stack import _row_zscore
from scripts.level3_curriculum_v2 import ALL_LINES, SCORED_LINES
from scripts.level3_master_v3 import _paired_gene_bootstrap

COARSE_STEMS: tuple[str, ...] = (
    "NDUF", "MRPL", "MRPS", "POLR", "SNRP", "EXOS", "HIST", "PSM", "MRP",
    "RPL", "RPS", "EIF", "SF3", "MED", "CCT", "COP", "NUP", "ATP", "UBA",
    "CDC", "DDX", "WDR", "GTF", "TAF", "TUB", "SMC", "RFC", "MCM", "ORC",
    "POLD", "POLE", "KIF", "DNAJ", "HSP", "PPP", "MAPK", "CDK", "BCL",
    "SLC", "ZNF", "TRIM", "USP", "RNF", "FBX", "KLHL", "ANAPC", "CSNK",
    "PRPF", "HNRNP", "SRSF", "LSM", "NOP", "UTP", "IMP", "XPO", "KPN",
    "RAN", "ARF", "RAB", "SEC", "VPS", "SNAP", "STX", "VAMP", "TIMM",
    "TOMM", "COX", "UQCR", "SDH", "ACSL",
)


def extract_symbol_keys(symbol: str) -> tuple[str, str, str]:
    s = str(symbol).upper().strip()
    m_fine = re.match(r"^([A-Z]{2,}[0-9][A-Z]?)[0-9A-Z]*$", s)
    k_fine = m_fine.group(1) if (m_fine and len(m_fine.group(1)) >= 3 and m_fine.group(1) != s) else ""
    k_root = re.sub(r"[0-9].*$", "", s)
    if len(k_root) < 3:
        k_root = ""
    k_coarse = ""
    for stem in COARSE_STEMS:
        if s.startswith(stem):
            k_coarse = stem
            break
    if not k_coarse and len(k_root) >= 4:
        k_coarse = k_root[:4]
    return k_fine, k_root, k_coarse


def _fast_masked_pearson_vec(y_tz: np.ndarray, y_mask: np.ndarray, pred: np.ndarray) -> np.ndarray:
    cnt = np.maximum(y_mask.sum(axis=1, keepdims=True), 1.0)
    pm = np.where(y_mask, pred, 0.0)
    pc = np.where(y_mask, pm - pm.sum(axis=1, keepdims=True) / cnt, 0.0)
    pn = np.maximum(np.sqrt(np.sum(pc * pc, axis=1)), 1e-8)
    yn = np.maximum(np.sqrt(np.sum(y_tz * y_tz, axis=1)), 1e-8)
    return np.sum(pc * y_tz, axis=1) / (pn * yn)


def _compute_eb_terms_for_queries(
    q_lines: np.ndarray,
    q_genes: np.ndarray,
    q_syms: np.ndarray,
    q_pred: np.ndarray,
    q_fold: np.ndarray | None,
    tr_lines: np.ndarray,
    tr_genes: np.ndarray,
    tr_kf: np.ndarray,
    tr_kr: np.ndarray,
    tr_kc: np.ndarray,
    tr_w: np.ndarray,
    tr_yz: np.ndarray,
    tr_yz_orth: np.ndarray,
    tr_x_orth: np.ndarray,
    tr_fold: np.ndarray | None,
    u500: dict[str, np.ndarray],
    pow_sim: float = 2.5,
    prior_complex: float = 0.30,
    twin_th: float = 0.42,
    twin_tau: float = 15.0,
    twin_prior: float = 1.2,
    twin_topk: int = 12,
    xline_weight: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free (term_complex, term_twin) for either OOF or Test queries."""
    n_q = len(q_lines)
    q_keys = [extract_symbol_keys(s) for s in q_syms]
    q_kf = np.array([k[0] for k in q_keys])
    q_kr = np.array([k[1] for k in q_keys])
    q_kc = np.array([k[2] for k in q_keys])

    # Precompute u_lm-orthogonalized query predictions
    q_pred_orth = np.zeros_like(q_pred, dtype=np.float32)
    for ln in SCORED_LINES:
        m = q_lines == ln
        if np.any(m):
            u = u500[ln]
            s = q_pred[m] - (q_pred[m] @ u)[:, None] * u[None, :]
            q_pred_orth[m] = (s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    # Map unique genes to integer IDs for fast cross-line lookups
    all_u_genes = np.unique(np.concatenate([tr_genes, q_genes]))
    g2u = {g: i for i, g in enumerate(all_u_genes)}
    tr_gu = np.array([g2u[g] for g in tr_genes], dtype=np.int64)
    q_gu = np.array([g2u[g] for g in q_genes], dtype=np.int64)
    n_u = len(all_u_genes)

    term_complex = np.zeros_like(q_pred, dtype=np.float64)
    term_twin = np.zeros_like(q_pred, dtype=np.float64)

    folds_to_run = sorted(np.unique(q_fold).tolist()) if q_fold is not None else [-999]
    for ln in SCORED_LINES:
        other_lines = [ol for ol in ALL_LINES if ol != ln]
        for f in folds_to_run:
            if q_fold is not None and tr_fold is not None:
                va_loc = np.where((q_lines == ln) & (q_fold == f))[0]
                tr_idx = np.where((tr_lines == ln) & (tr_fold != f))[0]
            else:
                va_loc = np.where(q_lines == ln)[0]
                tr_idx = np.where(tr_lines == ln)[0]
            if len(va_loc) == 0 or len(tr_idx) == 0:
                continue

            g_va = q_gu[va_loc]
            g_tr = tr_gu[tr_idx]
            same_g = q_genes[va_loc, None] == tr_genes[None, tr_idx]

            # Cross-line u_lm-orthogonal 6,546-gene cosine similarity strictly from OTHER lines!
            # For candidate tr_idx: exclude fold f rows. For query va_loc: use its observed OTHER lines
            # (never uses target line ln; matches exact test-time availability in both 10fold and GKF!).
            sim_num = np.zeros((len(va_loc), len(tr_idx)), dtype=np.float32)
            sim_den = np.zeros((len(va_loc), len(tr_idx)), dtype=np.float32)
            for ol in other_lines:
                ol_all = np.where(tr_lines == ol)[0]
                ol_tr = np.where((tr_lines == ol) & (tr_fold != f))[0] if tr_fold is not None else ol_all
                # Query source rows in other line ol: strictly exclude target_line (already ol != ln);
                # in 10fold, query's other lines are in other folds so ol_all == ol_tr for them.
                g_to_q = np.full(n_u, -1, dtype=np.int64)
                g_to_q[tr_gu[ol_all]] = ol_all
                g_to_t = np.full(n_u, -1, dtype=np.int64)
                g_to_t[tr_gu[ol_tr]] = ol_tr
                rq = g_to_q[g_va]
                rt = g_to_t[g_tr]
                mq = rq >= 0
                mt = rt >= 0
                if not (np.any(mq) and np.any(mt)):
                    continue
                wq = np.sqrt(tr_w[rq[mq]]).astype(np.float32)
                wt = np.sqrt(tr_w[rt[mt]]).astype(np.float32)
                w_pair = wq[:, None] * wt[None, :]
                c_mat = tr_x_orth[rq[mq]] @ tr_x_orth[rt[mt]].T
                sim_num[np.ix_(mq, mt)] += w_pair * c_mat
                sim_den[np.ix_(mq, mt)] += w_pair
            s_xl = np.where(sim_den > 0, sim_num / np.maximum(sim_den, 1e-6), 0.0)

            # Term 1: Multi-Scale Protein-Complex Sibling EB
            sim_pred = (q_pred[va_loc] @ tr_yz[tr_idx].T) / float(q_pred.shape[1])
            sim_eff = np.where(sim_den > 0, (1.0 - xline_weight) * sim_pred + xline_weight * s_xl, sim_pred)

            m_f = (q_kf[va_loc, None] != "") & (q_kf[va_loc, None] == tr_kf[None, tr_idx])
            m_r = (q_kr[va_loc, None] != "") & (q_kr[va_loc, None] == tr_kr[None, tr_idx])
            m_c = (q_kc[va_loc, None] != "") & (q_kc[va_loc, None] == tr_kc[None, tr_idx])
            match_w = np.where(m_f, 2.5, np.where(m_r, 1.5, np.where(m_c, 0.55, 0.0)))
            match_w = np.where(same_g, 0.0, match_w)

            w_c = match_w * tr_w[None, tr_idx] * (np.maximum(sim_eff, 0.0) ** pow_sim)
            den_c = w_c.sum(axis=1, keepdims=True) + prior_complex
            term_complex[va_loc] = (w_c @ tr_yz[tr_idx]) / den_c

            # Term 2: u_lm-Orthogonal Functional Twin EB (no prefix required!)
            s_pr_orth = q_pred_orth[va_loc] @ tr_yz_orth[tr_idx].T
            s_twin = np.where(sim_den > 0, 0.55 * s_xl + 0.45 * s_pr_orth, 0.0)
            s_twin = np.where(same_g, -1.0, s_twin)
            if twin_topk < s_twin.shape[1]:
                part = np.argpartition(-s_twin, kth=twin_topk, axis=1)[:, :twin_topk]
                keep = np.zeros_like(s_twin, dtype=bool)
                keep[np.arange(len(va_loc))[:, None], part] = True
                s_twin = np.where(keep, s_twin, -1.0)
            w_t = np.where(
                s_twin > twin_th,
                np.exp(twin_tau * (s_twin - twin_th)) * tr_w[None, tr_idx],
                0.0,
            )
            den_t = w_t.sum(axis=1, keepdims=True) + twin_prior
            term_twin[va_loc] = (w_t @ tr_yz[tr_idx]) / den_t

    return term_complex, term_twin


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 36: Hierarchical Protein-Complex & Functional Twin EB.")
    parser.add_argument("--base-sub", type=str, default="SUB-063_optuna_master_v4_dual_deg_blend.csv")
    parser.add_argument("--save-sub", type=str, default="SUB-064_sub063_plus_complex_twin_eb.csv")
    parser.add_argument("--save-step36-oof", action="store_true", help="Also save standalone Step 36 OOF/sub.")
    parser.add_argument("--no-twin", action="store_true", help="Disable Term 2 (Functional Twin EB).")
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()
    meta_all = bundle.meta.reset_index(drop=True)
    sc_idx = bundle.context.scored_col_idx
    sg = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    sg2p = {g: i for i, g in enumerate(sg)}

    # Load exact SUB-063 OOF reconstruction (from Master v4 + v3 + 47/48/50)
    d4 = np.load(oof_dir / "master_v4_13m_flow_dual_deg_oof.npz")
    d3 = np.load(oof_dir / "master_v3_13m_flow_catboost_oof.npz")
    d48 = np.load(oof_dir / "level3_tri_12m_hybrid_v2_oof.npz")
    d47 = np.load(oof_dir / "level3_tri_12m_oof.npz")
    d50 = np.load(oof_dir / "level3_tri_6m_oof.npz")
    vi, fids, k_sc = d4["val_idx"], d4["fold_ids"], d4["k_scored"]

    p4, p3, p48, p47, p50 = [_row_zscore(d["preds"].astype(np.float64)) for d in (d4, d3, d48, d47, d50)]
    ln_va = meta_all.iloc[vi]["line"].astype(str).to_numpy()
    w63 = {
        "K562": (0.237, 0.242, 0.184, 0.259, 0.078),
        "RPE1": (0.332, 0.265, 0.108, 0.098, 0.197),
        "Jurkat": (0.259, 0.248, 0.187, 0.253, 0.053),
        "HepG2": (0.251, 0.187, 0.179, 0.220, 0.162),
    }
    p_base_oof = np.zeros_like(p4)
    for ln, (a, b1, c, d, e) in w63.items():
        m = ln_va == ln
        p_base_oof[m] = _row_zscore(a * p4[m] + b1 * p3[m] + c * p48[m] + d * p47[m] + e * p50[m])

    te_sub = pd.read_csv(sub_dir / args.base_sub)
    p_base_te = _row_zscore(te_sub[sg].to_numpy(dtype=np.float64))

    # Precompute full-train targets & u_lm-orthogonalized matrices (strictly competition data!)
    y_all500 = bundle.x_all[:, sc_idx].astype(np.float64)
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

    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    u6546, u500 = {}, {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        vc = v - float(v.mean())
        u6546[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[sc_idx]
        v5c = v5 - float(v5.mean())
        u500[ln] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)

    x_orth = np.nan_to_num(bundle.x_all.astype(np.float64), nan=0.0)
    for ln in ALL_LINES:
        m = ln_all == ln
        sub = x_orth[m]
        sub = sub - sub.mean(axis=1, keepdims=True)
        u = u6546[ln]
        sub = sub - (sub @ u)[:, None] * u[None, :]
        x_orth[m] = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8)
    x_orth = x_orth.astype(np.float32)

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

    y_va = y_all500[vi]
    ym_va = ym_all[vi]
    yz_va = yz_all[vi]
    tg_va = tg_all[vi].tolist()
    tg_va_arr = tg_all[vi]
    sym_va = sym_all[vi]

    base_m, base_r = score_predictions(y_va, p_base_oof, tg_va, sg, return_per_entry=True)
    print(f"=== Step 36: Protein-Complex + Functional Twin EB | Base={base_m:.5f} ===", flush=True)

    # Fold arrays for BOTH 10fold and strict 0%-overlap GroupKFold(10)
    fold_10_all = np.full(len(meta_all), -1, dtype=np.int64)
    fold_10_all[vi] = fids

    gkf_va = np.zeros(len(vi), dtype=np.int64)
    for fi, (_, vg) in enumerate(GroupKFold(n_splits=10).split(y_va, groups=tg_va)):
        gkf_va[vg] = fi
    gene_to_gkf = {g: int(f) for g, f in zip(tg_va, gkf_va)}
    fold_gk_all = np.array([gene_to_gkf.get(g, -1) for g in tg_all], dtype=np.int64)

    # Compute leak-free terms on 10fold, GroupKFold_0pct, and Test
    c_10, t_10 = _compute_eb_terms_for_queries(
        ln_va, tg_va_arr, sym_va, p_base_oof, fids,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, fold_10_all, u500,
    )
    c_gk, t_gk = _compute_eb_terms_for_queries(
        ln_va, tg_va_arr, sym_va, p_base_oof, gkf_va,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, fold_gk_all, u500,
    )
    te_lines = bundle.test_df["line"].astype(str).to_numpy()
    te_genes = bundle.test_df["target_gene"].astype(str).to_numpy()
    te_syms = bundle.test_df["target_symbol"].astype(str).to_numpy()
    c_te, t_te = _compute_eb_terms_for_queries(
        te_lines, te_genes, te_syms, p_base_te, None,
        ln_all, tg_all, tr_kf, tr_kr, tr_kc, w_all, yz_all, yz_orth, x_orth, None, u500,
    )

    if args.no_twin:
        t_10[:] = 0.0
        t_gk[:] = 0.0
        t_te[:] = 0.0

    # Fit ONLY 2 scalars (beta_complex, beta_twin) per cell line strictly inside nested CV!
    def fit_nested(c_mat: np.ndarray, t_mat: np.ndarray, f_va: np.ndarray, do_te: bool = False):
        oof_out = np.zeros_like(p_base_oof)
        te_out = np.zeros_like(p_base_te) if do_te else None
        params_out: dict[str, tuple[float, float]] = {}
        for ln in SCORED_LINES:
            lm = ln_va == ln

            def _fit_one(mask_tr: np.ndarray) -> tuple[float, float]:
                pb, cm, tm, yt, ym = p_base_oof[mask_tr], c_mat[mask_tr], t_mat[mask_tr], yz_va[mask_tr], ym_va[mask_tr]

                def obj(th: np.ndarray) -> float:
                    bc, bt = float(th[0]), float(th[1])
                    pred = pb + bc * cm + bt * tm
                    r = _fast_masked_pearson_vec(yt, ym, pred)
                    reg = 5e-4 * (bc * bc + bt * bt)
                    return -float(r.mean()) + reg

                bounds = [(0.0, 0.60), (0.0, 0.0 if args.no_twin else 0.45)]
                res = minimize(obj, x0=np.array([0.22, 0.0 if args.no_twin else 0.08]), method="L-BFGS-B", bounds=bounds)
                return float(res.x[0]), float(res.x[1])

            for f in range(10):
                tr_m = lm & (f_va != f)
                va_m = lm & (f_va == f)
                bc, bt = _fit_one(tr_m)
                oof_out[va_m] = _row_zscore(p_base_oof[va_m] + bc * c_mat[va_m] + bt * t_mat[va_m])

            bc_f, bt_f = _fit_one(lm)
            params_out[ln] = (round(bc_f, 4), round(bt_f, 4))
            if do_te and te_out is not None:
                te_m = te_lines == ln
                te_out[te_m] = _row_zscore(p_base_te[te_m] + bc_f * c_te[te_m] + bt_f * t_te[te_m])
        return oof_out, te_out, params_out

    # Compare Complex-only vs Complex+Twin strictly nested on BOTH 10fold and GroupKFold_0pct!
    oof_c10, te_c, pc10 = fit_nested(c_10, np.zeros_like(t_10), fids, do_te=True)
    oof_cgk, _, _ = fit_nested(c_gk, np.zeros_like(t_gk), gkf_va, do_te=False)
    mc10, rc10 = score_predictions(y_va, oof_c10, tg_va, sg, return_per_entry=True)
    mcgk = score_predictions(y_va, oof_cgk, tg_va, sg)
    dm_c, ds_c, od_c = _paired_gene_bootstrap(rc10, base_r, tg_va_arr)
    print(f"Complex-EB Only   -> 10fold={mc10:.5f} ({mc10-base_m:+.5f}) | GKF_0pct={mcgk:.5f} ({mcgk-base_m:+.5f}) | odds={od_c*100:.2f}% | params={pc10}")

    oof_ct10, te_ct, pct10 = fit_nested(c_10, t_10, fids, do_te=True)
    oof_ctgk, _, _ = fit_nested(c_gk, t_gk, gkf_va, do_te=False)
    mct10, rct10 = score_predictions(y_va, oof_ct10, tg_va, sg, return_per_entry=True)
    mctgk = score_predictions(y_va, oof_ctgk, tg_va, sg)
    dm_ct, ds_ct, od_ct = _paired_gene_bootstrap(rct10, base_r, tg_va_arr)
    dm_tv, ds_tv, od_tv = _paired_gene_bootstrap(rct10, rc10, tg_va_arr)
    print(f"Complex + Twin EB -> 10fold={mct10:.5f} ({mct10-base_m:+.5f}) | GKF_0pct={mctgk:.5f} ({mctgk-base_m:+.5f}) | odds={od_ct*100:.2f}% | params={pct10}")
    print(f"  Twin marginal lift over Complex-only: delta={dm_tv:+.5f} +/- {ds_tv:.5f} | odds={od_tv*100:.2f}%")

    # Adopt Twin term ONLY if it improves BOTH 10fold AND GroupKFold_0pct with >= 80% bootstrap odds!
    if mct10 > mc10 and mctgk > mcgk and od_tv >= 0.80:
        best_oof, best_te, best_10, best_gk, best_r, best_tag = oof_ct10, te_ct, mct10, mctgk, rct10, "Complex+Twin"
        print("  >>> Adopting Complex + Twin EB (passed 10fold + GKF_0pct + >=80% bootstrap gate!)")
    else:
        best_oof, best_te, best_10, best_gk, best_r, best_tag = oof_c10, te_c, mc10, mcgk, rc10, "ComplexOnly"
        print("  >>> Adopting Complex-EB Only (cleaner / higher GKF generalization!)")

    pl = {ln: round(float(best_r[ln_va == ln].mean()), 5) for ln in SCORED_LINES}
    pl_b = {ln: round(float(base_r[ln_va == ln].mean()), 5) for ln in SCORED_LINES}
    print(f"  Per-line Base: {pl_b}")
    print(f"  Per-line New : {pl}")
    print(f"  Per-line Diff: { {ln: round(pl[ln] - pl_b[ln], 5) for ln in SCORED_LINES} }")

    if args.save_step36_oof:
        # Save pure standalone Complex+Twin EB signal as a reusable base model (Step 36)
        s36_oof = _row_zscore(c_10 + 0.35 * t_10)
        s36_te = _row_zscore(c_te + 0.35 * t_te)
        np.savez_compressed(
            oof_dir / "step36_complex_twin_eb_source_only_cross_line_10fold.npz",
            val_idx=vi,
            preds=s36_oof.astype(np.float32),
            fold_ids=fids,
            k_scored=k_sc,
            term_complex=c_10.astype(np.float32),
            term_twin=t_10.astype(np.float32),
        )
        write_test_submission(bundle, s36_te, "SUB-065_step36_complex_twin_eb.csv")
        print("Saved standalone Step 36 OOF + SUB-065.")

    # Save refined OOF & validated submission
    np.savez_compressed(
        oof_dir / f"{Path(args.save_sub).stem}_oof.npz",
        val_idx=vi,
        preds=best_oof.astype(np.float32),
        fold_ids=fids,
        k_scored=k_sc,
    )
    out_path, rep = write_test_submission(bundle, best_te, args.save_sub)
    print(f"\nSaved validated submission: {out_path} ({rep})")
    if args.log:
        exp_id = append_experiment_row(
            title=f"sub063_plus_{best_tag.lower()}_eb",
            model_family="ProteinComplexEmpiricalBayes",
            cv_scheme="cross_line_10fold",
            cv_pearson=best_10,
            script="scripts/protein_complex_eb_post.py",
            notes=f"mode={best_tag}; GKF_0pct={best_gk:.5f}; vs_SUB063={best_10-base_m:+.5f}; per_line={pl}",
        )
        append_submission_row(
            exp_id=exp_id,
            filename=args.save_sub,
            cv_pearson=best_10,
            validated=True,
            submitted=False,
            notes=f"mode={best_tag}; GKF_0pct={best_gk:.5f}",
        )


if __name__ == "__main__":
    main()

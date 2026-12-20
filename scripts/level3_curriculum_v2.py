"""Strictly In-Curriculum 3-Stage Pipeline: Rich L2 Gate + 1D u_lm Subspace + Fitness L3 XGB+LGB.

100% strictly within INF8245AE Lectures 1-12 (zero diffusion / flow matching):
  Stage 1 (Level-2 Rich Context-Gated Simplex Stack, Lectures 9-11):
    Learns per-line softmax weights over base models gated on k_scored, epistemic
    disagreement, target baseline expression, source-line presence indicators, and
    source biological fitness (z-scored log1p(n_cells)) / stress summaries.
  Stage 2 (Exact-Pearson 1D u_lm Subspace Corrector, Lectures 1-2, 6):
    Fixes the systematic row-normalized target asymmetry and n_cells essentiality
    offset along the known line_mean_response PC1 axis u_l via L2-regularized
    L-BFGS-B directly maximizing entry-wise Pearson correlation inside each fold.
  Stage 3 (Assignment-3 to_long Residual XGBoost + LightGBM, Lectures 8-9):
    Per-line beta_l margin-scaled residual boosting with per-gene epistemic
    disagreement, source fitness/stress features, target/output gene-family prefixes
    (from genes.csv / target_symbol), and biological baseline contrasts.

Memory-safe: uses float32 feature tables and explicit per-fold cleanup (< 3 GB RAM).
"""

from __future__ import annotations

import argparse
import gc
import math
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize

from knockdown.metrics import score_predictions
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

DEFAULT_CURR_TAGS: list[str] = [
    "step2_cross_line_ridge_source_only",
    "step8_sixline_bayesian_gp_source_only",
    "step10_sharp_pairwise_gp_source_only",
    "step15_subspace_bayesian_gp_source_only",
    "step17_gpu_bioaug_crossline_attn_source_only",
    "step18_gpu_bioaug_raw6546_source_only",
    "step19_gpu_swa_grok_attn_source_only",
    "step20_gpu_swa_grok_raw6546_source_only",
    "step21_gpu_unified_moe_source_only",
    "step23_gpu_attn_raw6546_source_only",
    "step26_gpu_unified_moe4_source_only",
]

TAG_TO_SUBFILE: dict[str, str] = {
    "step2_cross_line_ridge_source_only": "SUB-002_step2_cross_line_ridge.csv",
    "step8_sixline_bayesian_gp_source_only": "SUB-009_step8_sixline_gp.csv",
    "step10_sharp_pairwise_gp_source_only": "SUB-012_step10_sharp_pairwise_gp.csv",
    "step15_subspace_bayesian_gp_source_only": "SUB-022_step15_subspace_bayesian_gp.csv",
    "step17_gpu_bioaug_crossline_attn_source_only": "SUB-025_step17_gpu_bioaug_crossline_attn.csv",
    "step18_gpu_bioaug_raw6546_source_only": "SUB-026_step18_gpu_bioaug_raw6546.csv",
    "step19_gpu_swa_grok_attn_source_only": "SUB-028_step19_gpu_swa_grok_attn.csv",
    "step19b_gpu_swa_grok_attn_fulltest_source_only": "SUB-061_step19b_gpu_swa_grok_attn_fulltest.csv",
    "step20_gpu_swa_grok_raw6546_source_only": "SUB-029_step20_gpu_swa_grok_raw6546.csv",
    "step20b_gpu_swa_grok_raw6546_fulltest_source_only": "SUB-062_step20b_gpu_swa_grok_raw6546_fulltest.csv",
    "step21_gpu_unified_moe_source_only": "SUB-031_step21_gpu_unified_moe.csv",
    "step22_gpu_flow_bridge_source_only": "SUB-032_step22_gpu_flow_bridge.csv",
    "step22b_gpu_flow_bridge_fulltest_source_only": "SUB-059_step22b_gpu_flow_bridge_fulltest.csv",
    "step23_gpu_attn_raw6546_source_only": "SUB-033_step23_gpu_attn_raw6546.csv",
    "step23b_gpu_attn_raw6546_fulltest_source_only": "SUB-060_step23b_gpu_attn_raw6546_fulltest.csv",
    "step26_gpu_unified_moe4_source_only": "SUB-039_step26_gpu_unified_moe4.csv",
    "step26b_gpu_unified_moe4_fulltest_source_only": "SUB-051_step26b_gpu_unified_moe4_fulltest.csv",
    "step27_gpu_fitness_moe4_source_only": "SUB-042_step27_gpu_fitness_moe4.csv",
    "step28_gpu_iter_refiner_source_only": "SUB-043_step28_gpu_iter_refiner.csv",
    "step29_gpu_fitness_attn_raw6546_source_only": "SUB-044_step29_gpu_fitness_attn_raw6546.csv",
    "step30_cpu_multiview_gp_source_only": "SUB-045_step30_cpu_multiview_gp.csv",
    "step31_gpu_pairwise_poe_source_only": "SUB-046_step31_gpu_pairwise_poe.csv",
    "step32_gpu_crossgene_dit_source_only": "SUB-053_step32_gpu_crossgene_dit.csv",
    "step33_gpu_crossgene_axial_source_only": "SUB-054_step33_gpu_crossgene_axial.csv",
    "step34_gpu_latent_ddim_source_only": "SUB-055_step34_gpu_latent_ddim.csv",
    "step35_cpu_noise_ridge_source_only": "SUB-057_step35_cpu_noise_ridge.csv",
    "step36_complex_twin_eb_source_only": "SUB-065_step36_complex_twin_eb.csv",
    "step39_gpu_perturb_icl_source_only": "SUB-070_step39_gpu_perturb_icl.csv",
    "step40_gpu_pathway_perceiver_source_only": "SUB-071_step40_gpu_pathway_perceiver.csv",
    "step40b_gpu_pathway_perceiver_v2_source_only": "SUB-076_step40b_gpu_pathway_perceiver_v2.csv",
    "step41_gpu_systema_tensor_source_only": "SUB-072_step41_gpu_systema_tensor.csv",
    "step41b_gpu_systema_tensor_v2_source_only": "SUB-073_step41b_gpu_systema_tensor_v2.csv",
    "step42_gpu_rectified_flow_icl_source_only": "SUB-074_step42_gpu_rectified_flow_icl.csv",
    "step42b_gpu_rectified_flow_v2_source_only": "SUB-082_step42b_gpu_rectified_flow_v2.csv",
    "step42c_gpu_rectified_flow_icl_v2_source_only": "SUB-085_step42c_gpu_rectified_flow_icl_v2.csv",
    "step42d_gpu_rectified_flow_icl_v3_source_only": "SUB-099_step42d_gpu_rectified_flow_icl_v3.csv",
    "step43_gpu_perturb_icl_v2_source_only": "SUB-079_step43_gpu_perturb_icl_v2.csv",
    "step44_gpu_bidir_perceiver_source_only": "SUB-080_step44_gpu_bidir_perceiver.csv",
    "step45_gpu_bidir_perceiver_v3_source_only": "SUB-086_step45_gpu_bidir_perceiver_v3.csv",
    "step46_gpu_gene_graph_6546_source_only": "SUB-088_step46_gpu_gene_graph_6546.csv",
    "step46b_gpu_fast_gene_graph_6546_source_only": "SUB-094_step46b_gpu_fast_gene_graph_6546.csv",
    "step47_gpu_sign_mag_regime_source_only": "SUB-089_step47_gpu_sign_mag_regime.csv",
    "step48_gpu_dirichlet_pathway_mixture_source_only": "SUB-092_step48_gpu_dirichlet_pathway_mixture.csv",
    "step48b_gpu_cosine_dirichlet_v2_source_only": "SUB-093_step48b_gpu_cosine_dirichlet_v2.csv",
    "step49_gpu_jurkat_specialist_source_only": "SUB-095_step49_gpu_jurkat_specialist.csv",
    "step50_gpu_gene500_transformer_source_only": "SUB-100_step50_gpu_gene500_transformer.csv",
    "step26c_gpu_unified_moe5_sqrt500_source_only": "SUB-083_step26c_gpu_unified_moe5_sqrt500.csv",
}


def _extract_prefix(sym: str) -> str:
    m = re.match(r"^([A-Z]{2,5})", str(sym).upper())
    return m.group(1) if m else ""


def compute_source_bio_features(
    query_lines: np.ndarray,
    query_genes: np.ndarray,
    pool_meta: pd.DataFrame,
    pool_y500: np.ndarray,
    u_lm_500: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leak-free per-source presence, z_log_nc, c_src, and log1p(rms_src) of shape (N, 6)."""
    lmu, lsd = {}, {}
    for ln in ALL_LINES:
        vals = np.log1p(
            pool_meta.loc[pool_meta["line"] == ln, "n_cells"].to_numpy(dtype=np.float64)
        )
        lmu[ln] = float(vals.mean()) if len(vals) else 0.0
        lsd[ln] = max(float(vals.std()), 1e-6) if len(vals) else 1.0

    src_info: dict[tuple[str, str], tuple[float, float, float]] = {}
    for idx_r, (ln, g, nc) in enumerate(
        zip(pool_meta["line"], pool_meta["target_gene"], pool_meta["n_cells"])
    ):
        s_ln, s_g = str(ln), str(g)
        lz = float(np.clip((math.log1p(float(nc)) - lmu[s_ln]) / lsd[s_ln], -4.0, 4.0))
        v5 = pool_y500[idx_r].astype(np.float64)
        m5 = ~np.isnan(v5)
        cnt = int(m5.sum())
        if cnt >= 2:
            v5c = np.where(m5, v5 - float(np.nansum(v5)) / cnt, 0.0)
            rms = float(np.sqrt(np.sum(v5c * v5c) / cnt))
            cs = float(np.dot(v5c / max(rms, 1e-8), u_lm_500[s_ln]))
        else:
            rms, cs = 0.0, 0.0
        src_info[(s_ln, s_g)] = (lz, cs, math.log1p(rms))

    n_q = len(query_lines)
    src_has = np.zeros((n_q, 6), dtype=np.float64)
    src_lnc = np.zeros((n_q, 6), dtype=np.float64)
    src_c = np.zeros((n_q, 6), dtype=np.float64)
    src_rms = np.zeros((n_q, 6), dtype=np.float64)
    for i, (t_ln, g) in enumerate(zip(query_lines, query_genes)):
        st, sg = str(t_ln), str(g)
        for s_i, s_ln in enumerate(ALL_LINES):
            if s_ln != st and (s_ln, sg) in src_info:
                src_has[i, s_i] = 1.0
                src_lnc[i, s_i], src_c[i, s_i], src_rms[i, s_i] = src_info[(s_ln, sg)]
    return src_has, src_lnc, src_c, src_rms


def _summarize_src_bio(
    src_has: np.ndarray, src_lnc: np.ndarray, src_c: np.ndarray, src_rms: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cnt = np.maximum(src_has.sum(axis=1, keepdims=True), 1.0)
    mean_lnc = (src_lnc * src_has).sum(axis=1, keepdims=True) / cnt
    min_lnc = np.where(src_has > 0.5, src_lnc, 10.0).min(axis=1, keepdims=True)
    min_lnc = np.where(src_has.sum(axis=1, keepdims=True) > 0.5, min_lnc, 0.0)
    mean_c = (src_c * src_has).sum(axis=1, keepdims=True) / cnt
    mean_rms = (src_rms * src_has).sum(axis=1, keepdims=True) / cnt
    return mean_lnc, min_lnc, mean_c, mean_rms


def fit_apply_1d_ulm_pearson(
    p_tr: np.ndarray,
    y_tr_z: np.ndarray,
    m_tr: np.ndarray,
    x_tr: np.ndarray,
    p_va: np.ndarray,
    x_va: np.ndarray,
    u_vec: np.ndarray,
    l2_u: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized 1D u_lm shift maximizing EXACT masked Pearson via L-BFGS-B."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    xtr_s = np.hstack([np.ones((len(x_tr), 1)), (x_tr - mu) / sd])
    xva_s = np.hstack([np.ones((len(x_va), 1)), (x_va - mu) / sd])

    cnt = np.maximum(m_tr.sum(axis=1, keepdims=True), 1.0)
    p_m = np.where(m_tr, p_tr, 0.0)
    p_c = np.where(m_tr, p_m - p_m.sum(axis=1, keepdims=True) / cnt, 0.0)
    u_m = np.where(m_tr, u_vec[None, :], 0.0)
    u_c = np.where(m_tr, u_m - u_m.sum(axis=1, keepdims=True) / cnt, 0.0)
    yn = np.maximum(np.sqrt(np.sum(y_tr_z * y_tr_z, axis=1)), 1e-8)

    a_py = np.sum(p_c * y_tr_z, axis=1) / yn
    a_uy = np.sum(u_c * y_tr_z, axis=1) / yn
    g_pp = np.sum(p_c * p_c, axis=1)
    g_pu = np.sum(p_c * u_c, axis=1)
    g_uu = np.sum(u_c * u_c, axis=1)
    inv_n = 1.0 / max(len(x_tr), 1)

    def fg(w: np.ndarray) -> tuple[float, np.ndarray]:
        d = xtr_s @ w
        num = a_py + d * a_uy
        den2 = np.maximum(g_pp + 2.0 * d * g_pu + (d * d) * g_uu, 1e-12)
        inv_d = 1.0 / np.sqrt(den2)
        pear = num * inv_d
        d_pear = a_uy * inv_d - num * (g_pu + d * g_uu) * (inv_d**3)
        loss = -float(np.sum(pear)) * inv_n + 0.5 * l2_u * float(np.sum(w[1:] ** 2))
        grad = -(xtr_s.T @ d_pear) * inv_n
        grad[1:] += l2_u * w[1:]
        return loss, grad

    res = minimize(fg, np.zeros(xtr_s.shape[1]), jac=True, method="L-BFGS-B")
    dc_va = xva_s @ res.x
    p_va_new = _row_zscore(p_va + dc_va[:, None] * u_vec[None, :])
    return p_va_new, dc_va


def make_v2_long_features(
    p_s2: np.ndarray,
    p_l2: np.ndarray,
    base_list: list[np.ndarray],
    base_tags: list[str],
    src_6: np.ndarray,
    lines_idx: np.ndarray,
    k_scored: np.ndarray,
    kd_base: np.ndarray,
    kd_base_diff: np.ndarray,
    mean_lnc: np.ndarray,
    min_lnc: np.ndarray,
    mean_c: np.ndarray,
    mean_rms: np.ndarray,
    base_tgt_500: np.ndarray,
    base_diff_500: np.ndarray,
    lm_resp_500: np.ndarray,
    tg_pref_id: np.ndarray,
    out_pref_id: np.ndarray,
    same_fam: np.ndarray,
    n_pref_cats: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Memory-compact float32 to_long DataFrame of shape (N * 500, F)."""
    n, g_n = p_s2.shape
    ps = p_s2.astype(np.float32)
    pl2 = p_l2.astype(np.float32)
    ulm_shift = (ps - pl2).astype(np.float32)

    all_stack = np.stack([p.astype(np.float32) for p in base_list], axis=0)
    nn_idx = [i for i, t in enumerate(base_tags) if "gpu_" in t]
    nn_stack = all_stack[nn_idx] if nn_idx else all_stack

    std_all = np.std(all_stack, axis=0).astype(np.float32)
    std_nn = np.std(nn_stack, axis=0).astype(np.float32)
    rng_nn = (np.max(nn_stack, axis=0) - np.min(nn_stack, axis=0)).astype(np.float32)
    row_std_nn = np.repeat(np.mean(std_nn, axis=1).astype(np.float32), g_n)

    # Family contrasts (dynamic across whatever model tags are passed!)
    tag_map = {t: all_stack[i] for i, t in enumerate(base_tags)}
    p_ridge = tag_map.get("step2_cross_line_ridge_source_only", pl2)
    gp_list = [tag_map[t] for t in base_tags if "gp_" in t]
    p_gp = np.mean(gp_list, axis=0).astype(np.float32) if gp_list else pl2
    raw_list = [tag_map[t] for t in base_tags if "raw6546" in t]
    p_raw = np.mean(raw_list, axis=0).astype(np.float32) if raw_list else pl2
    moe_list = [tag_map[t] for t in base_tags if "moe" in t]
    p_moe = np.mean(moe_list, axis=0).astype(np.float32) if moe_list else pl2
    iter_list = [tag_map[t] for t in base_tags if ("iter" in t or "poe" in t or "flow" in t)]
    p_div = np.mean(iter_list, axis=0).astype(np.float32) if iter_list else p_raw

    s_cnt = (~np.isnan(src_6)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = np.where(
            s_cnt > 0, np.nansum(src_6, axis=1) / np.maximum(s_cnt, 1), np.nan
        ).astype(np.float32)
        s_std = np.where(s_cnt >= 2, np.nanstd(src_6, axis=1), np.nan).astype(np.float32)

    bt = base_tgt_500[lines_idx].astype(np.float32)
    bd = base_diff_500[lines_idx].astype(np.float32)
    lm = lm_resp_500[lines_idx].astype(np.float32)
    mlnc_rep = np.repeat(mean_lnc.ravel().astype(np.float32), g_n)
    lm_x_lnc = (lm.ravel() * mlnc_rep).astype(np.float32)

    cols: dict[str, object] = {
        "p_s2": ps.ravel(),
        "p_s2_abs": np.abs(ps).ravel(),
        "ulm_shift": ulm_shift.ravel(),
        "p_ridge": p_ridge.ravel(),
        "p_gp": p_gp.ravel(),
        "p_raw": p_raw.ravel(),
        "p_moe": p_moe.ravel(),
        "p_div": p_div.ravel(),
        "std_nn": std_nn.ravel(),
        "std_all": std_all.ravel(),
        "rng_nn": rng_nn.ravel(),
        "row_std_nn": row_std_nn,
        "diff_moe_raw": (p_moe - p_raw).ravel(),
        "diff_div_moe": (p_div - p_moe).ravel(),
        "diff_gp_s2": (p_gp - ps).ravel(),
        "diff_s2_ridge": (ps - p_ridge).ravel(),
        "source_mean": s_mean.ravel(),
        "source_std": s_std.ravel(),
        "source_cnt": s_cnt.astype(np.float32).ravel(),
        "baseline_target": bt.ravel(),
        "baseline_diff": bd.ravel(),
        "line_mean_resp": lm.ravel(),
        "lm_x_lnc": lm_x_lnc,
        "mean_lnc": mlnc_rep,
        "min_lnc": np.repeat(min_lnc.ravel().astype(np.float32), g_n),
        "mean_c": np.repeat(mean_c.ravel().astype(np.float32), g_n),
        "mean_rms": np.repeat(mean_rms.ravel().astype(np.float32), g_n),
        "k_scored": np.repeat(k_scored.astype(np.float32), g_n),
        "kd_baseline": np.repeat(kd_base.astype(np.float32), g_n),
        "kd_base_diff": np.repeat(kd_base_diff.astype(np.float32), g_n),
        "same_family": same_fam.astype(np.float32).ravel(),
        "tg_family": pd.Categorical(
            np.repeat(tg_pref_id.astype(np.int32), g_n), categories=range(n_pref_cats)
        ),
        "line": pd.Categorical(np.repeat(lines_idx, g_n), categories=range(4)),
        "gene": pd.Categorical(np.tile(np.arange(g_n, dtype=np.int32), n), categories=range(g_n)),
    }
    for k_i, ln in enumerate(ALL_LINES):
        cols[f"src_{ln}"] = src_6[:, k_i, :].ravel()

    del all_stack, nn_stack
    return pd.DataFrame(cols), ps.ravel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly In-Curriculum 3-Stage Refiner v2.")
    parser.add_argument("--tags", nargs="+", default=DEFAULT_CURR_TAGS)
    parser.add_argument("--l2-gate", type=float, default=0.30)
    parser.add_argument("--l2-ulm", type=float, default=0.002)
    parser.add_argument("--n-trees", type=int, default=40)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()

    tags = list(args.tags)
    print(f"=== Strictly In-Curriculum 3-Stage Pipeline ({len(tags)} base models) ===", flush=True)
    base_list: list[np.ndarray] = []
    val_idx = fold_ids = k_scored = None
    for tag in tags:
        d = np.load(oof_dir / f"{tag}_cross_line_10fold.npz")
        if val_idx is None:
            val_idx, fold_ids, k_scored = d["val_idx"], d["fold_ids"], d["k_scored"]
        else:
            assert np.array_equal(val_idx, d["val_idx"])
        base_list.append(_row_zscore(d["preds"].astype(np.float64)))

    assert val_idx is not None and fold_ids is not None and k_scored is not None
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    sc_l2i = {ln: i for i, ln in enumerate(SCORED_LINES)}
    lines_idx = np.array([sc_l2i[str(ln)] for ln in lines_arr], dtype=np.int32)

    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    y500_all = bundle.x_all[:, bundle.context.scored_col_idx]  # float32!

    # Biological baseline & line-mean features
    b_df = bundle.context.baseline_df.set_index("line")[gene_cols]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    g2c = {g: i for i, g in enumerate(gene_cols)}
    sc_idx = bundle.context.scored_col_idx
    base_tgt_500 = np.vstack([b_log[ln][sc_idx] for ln in SCORED_LINES])
    base_mean_500 = np.mean([b_log[ln][sc_idx] for ln in ALL_LINES], axis=0)
    base_diff_500 = base_tgt_500 - base_mean_500[None, :]

    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    lm_resp_500 = np.vstack(
        [
            np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0)
            for ln in SCORED_LINES
        ]
    )
    u_lm_500: dict[str, np.ndarray] = {}
    for ln in ALL_LINES:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0)
        vc = v - float(v.mean())
        u_lm_500[ln] = vc / max(float(np.linalg.norm(vc)), 1e-8)

    b6_va = np.array(
        [[b_log[s_ln][g2c[g]] if g in g2c else 0.0 for s_ln in ALL_LINES] for g in tg_va],
        dtype=np.float64,
    )
    kd_base = np.array(
        [b_log[str(ln)][g2c[g]] if g in g2c else 0.0 for ln, g in zip(lines_arr, tg_va)],
        dtype=np.float64,
    )
    kd_base_diff = kd_base - b6_va.mean(axis=1)
    b_expr_z = (kd_base - kd_base.mean()) / max(float(kd_base.std()), 1e-6)

    # Gene symbol family prefixes (from provided genes.csv & target_symbol)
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
    out_pref_id = np.array([p2id.get(p, 0) for p in out_prefs], dtype=np.int32)
    same_fam_va = np.array(
        [[(vp != "" and vp == op) for op in out_prefs] for vp in va_prefs], dtype=bool
    )

    # Compute leak-free source bio features for OOF (strictly fold-masked pool per fold!)
    n_va = len(val_idx)
    src_has_va = np.zeros((n_va, 6), dtype=np.float64)
    src_lnc_va = np.zeros((n_va, 6), dtype=np.float64)
    src_c_va = np.zeros((n_va, 6), dtype=np.float64)
    src_rms_va = np.zeros((n_va, 6), dtype=np.float64)
    for f in range(10):
        va_m = fold_ids == f
        pool_m = full_folds != f
        sh, sl, sc_, sr = compute_source_bio_features(
            lines_arr[va_m],
            meta_va["target_gene"].to_numpy()[va_m],
            bundle.meta.loc[pool_m],
            y500_all[pool_m],
            u_lm_500,
        )
        src_has_va[va_m], src_lnc_va[va_m], src_c_va[va_m], src_rms_va[va_m] = sh, sl, sc_, sr

    mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va = _summarize_src_bio(
        src_has_va, src_lnc_va, src_c_va, src_rms_va
    )

    # === STAGE 1: Level-2 Rich Context-Gated Simplex Stack (Nested 10-Fold) ===
    z_orig_va = _build_gate_features(k_scored, [None] * len(base_list), base_list, b_expr_z)
    z_rich_va = np.hstack([z_orig_va, src_has_va, mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va])
    valid_all, a_all, g_all = _precompute_row_stats(base_list, y_va, tg_va, scored_genes)

    oof_l2 = np.zeros_like(base_list[0])
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f) & valid_all, lm & (fold_ids == f)
            th = _fit_gated_simplex(a_all[tr], g_all[tr], z_rich_va[tr], l2_gate=args.l2_gate)
            oof_l2[va] = _apply_gated_simplex([p[va] for p in base_list], z_rich_va[va], th)
    oof_l2 = _row_zscore(oof_l2)
    m_l2, r_l2 = score_predictions(y_va, oof_l2, tg_va, scored_genes, return_per_entry=True)
    pl_l2 = {ln: round(float(r_l2[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
    print(f"Stage 1 (L2 Rich Context-Gated Stack): {m_l2:.5f} | {pl_l2}", flush=True)

    # Masked standardized targets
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
    y_target_z_zero = np.where(y_mask, y_c / np.maximum(y_std, 1e-6), 0.0)
    y_target_z_nan = np.where(y_mask, y_target_z_zero, np.nan).astype(np.float32)

    # === STAGE 2: Exact-Pearson 1D u_lm Fitness Subspace Corrector (Nested 10-Fold) ===
    u_mat_va = np.vstack([u_lm_500[str(ln)] for ln in lines_arr])
    c_stack_va = np.sum(oof_l2 * u_mat_va, axis=1, keepdims=True)
    c_models_va = np.column_stack([np.sum(p * u_mat_va, axis=1) for p in base_list])
    x_u_va = np.hstack(
        [
            src_lnc_va,
            mean_lnc_va,
            min_lnc_va,
            src_c_va,
            mean_c_va,
            src_rms_va,
            mean_rms_va,
            src_has_va,
            b6_va,
            (k_scored == 1).astype(np.float64)[:, None],
            (k_scored == 3).astype(np.float64)[:, None],
            c_stack_va,
            c_models_va,
        ]
    )

    oof_s2 = np.zeros_like(oof_l2)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            oof_s2[va], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr], y_target_z_zero[tr], y_mask[tr], x_u_va[tr],
                oof_l2[va], x_u_va[va], u_lm_500[ln], l2_u=args.l2_ulm,
            )
    m_s2, r_s2 = score_predictions(y_va, oof_s2, tg_va, scored_genes, return_per_entry=True)
    f_s2 = [float(r_s2[fold_ids == f].mean()) for f in range(10)]
    pl_s2 = {ln: round(float(r_s2[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
    print(f"Stage 2 (+Exact-Pearson 1D u_lm):      {m_s2:.5f} (delta={m_s2 - m_l2:+.5f}) | {pl_s2}", flush=True)

    # Prepare Test predictions for Stages 1, 2, 3 if needed
    do_test = (not args.skip_test) and (args.save_sub is not None)
    x_te_df = bm_te = te_lines_1d = te_s2 = None
    if do_test:
        te_list = [
            _row_zscore(
                pd.read_csv(sub_dir / TAG_TO_SUBFILE[t])[scored_genes].to_numpy(dtype=np.float64)
            )
            for t in tags
        ]
        te_lines = bundle.test_df["line"].to_numpy()
        te_genes = bundle.test_df["target_gene"].to_numpy()
        te_lines_idx = np.array([sc_l2i[str(ln)] for ln in te_lines], dtype=np.int32)
        sc_meta = bundle.meta.loc[~bundle.meta["extra_line"]]
        g_cnt = sc_meta.groupby("target_gene")["line"].nunique().to_dict()
        k_te = np.array([int(g_cnt.get(str(g), 1)) for g in te_genes], dtype=np.int64)

        b6_te = np.array(
            [[b_log[s_ln][g2c[str(g)]] if str(g) in g2c else 0.0 for s_ln in ALL_LINES] for g in te_genes],
            dtype=np.float64,
        )
        kd_base_te = np.array(
            [b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0 for ln, g in zip(te_lines, te_genes)],
            dtype=np.float64,
        )
        kd_base_diff_te = kd_base_te - b6_te.mean(axis=1)
        b_te_z = (kd_base_te - kd_base_te.mean()) / max(float(kd_base_te.std()), 1e-6)

        src_has_te, src_lnc_te, src_c_te, src_rms_te = compute_source_bio_features(
            te_lines, te_genes, bundle.meta, y500_all, u_lm_500
        )
        mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te = _summarize_src_bio(
            src_has_te, src_lnc_te, src_c_te, src_rms_te
        )
        z_orig_te = _build_gate_features(k_te, [None] * len(te_list), te_list, b_te_z)
        z_rich_te = np.hstack([z_orig_te, src_has_te, mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te])

        te_l2 = np.zeros_like(te_list[0])
        for ln in SCORED_LINES:
            tr_l = (lines_arr == ln) & valid_all
            te_l = te_lines == ln
            th = _fit_gated_simplex(a_all[tr_l], g_all[tr_l], z_rich_va[tr_l], l2_gate=args.l2_gate)
            te_l2[te_l] = _apply_gated_simplex([p[te_l] for p in te_list], z_rich_te[te_l], th)
        te_l2 = _row_zscore(te_l2)

        u_mat_te = np.vstack([u_lm_500[str(ln)] for ln in te_lines])
        c_stack_te = np.sum(te_l2 * u_mat_te, axis=1, keepdims=True)
        c_models_te = np.column_stack([np.sum(p * u_mat_te, axis=1) for p in te_list])
        x_u_te = np.hstack(
            [
                src_lnc_te, mean_lnc_te, min_lnc_te, src_c_te, mean_c_te, src_rms_te, mean_rms_te,
                src_has_te, b6_te,
                (k_te == 1).astype(np.float64)[:, None],
                (k_te == 3).astype(np.float64)[:, None],
                c_stack_te, c_models_te,
            ]
        )
        te_s2 = np.zeros_like(te_l2)
        for ln in SCORED_LINES:
            tr_l = lines_arr == ln
            te_l = te_lines == ln
            te_s2[te_l], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr_l], y_target_z_zero[tr_l], y_mask[tr_l], x_u_va[tr_l],
                te_l2[te_l], x_u_te[te_l], u_lm_500[ln], l2_u=args.l2_ulm,
            )

        te_prefs = [_extract_prefix(s) for s in bundle.test_df["target_symbol"].astype(str)]
        te_pref_id = np.array([p2id.get(p, 0) for p in te_prefs], dtype=np.int32)
        same_fam_te = np.array(
            [[(tp != "" and tp == op) for op in out_prefs] for tp in te_prefs], dtype=bool
        )
        src_6_te = build_source_500(te_lines, te_genes, bundle.meta, y500_all)
        x_te_df, bm_te = make_v2_long_features(
            te_s2, te_l2, te_list, tags, src_6_te, te_lines_idx, k_te, kd_base_te, kd_base_diff_te,
            mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te, base_tgt_500, base_diff_500,
            lm_resp_500, te_pref_id, out_pref_id, same_fam_te, n_pref_cats,
        )
        te_lines_1d = np.repeat(te_lines_idx, len(scored_genes))
        del te_list, src_6_te
        gc.collect()

    # === STAGE 3: Per-Line Beta-Scaled to_long XGBoost + LightGBM (Nested 10-Fold) ===
    oof_xgb = np.zeros_like(oof_s2)
    oof_lgb = np.zeros_like(oof_s2)
    te_xgb_accum = np.zeros_like(te_s2) if do_test else None
    te_lgb_accum = np.zeros_like(te_s2) if do_test else None
    gain_accum: dict[str, float] = {}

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
        va_idx_l = np.where(va_m)[0]

        x_tr_df, bm_tr = make_v2_long_features(
            oof_s2[tr_idx], oof_l2[tr_idx], [p[tr_idx] for p in base_list], tags, src_6_f[tr_idx],
            lines_idx[tr_idx], k_scored[tr_idx], kd_base[tr_idx], kd_base_diff[tr_idx],
            mean_lnc_va[tr_idx], min_lnc_va[tr_idx], mean_c_va[tr_idx], mean_rms_va[tr_idx],
            base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[tr_idx], out_pref_id,
            same_fam_va[tr_idx], n_pref_cats,
        )
        y_tr_1d = y_target_z_nan[tr_idx].ravel()
        valid_tr = ~np.isnan(y_tr_1d)

        tr_lines_1d = np.repeat(lines_idx[tr_idx], len(scored_genes))
        va_lines_1d = np.repeat(lines_idx[va_idx_l], len(scored_genes))
        beta_l = np.zeros(4, dtype=np.float64)
        for l_i in range(4):
            ml = valid_tr & (tr_lines_1d == l_i)
            beta_l[l_i] = float(
                np.dot(bm_tr[ml], y_tr_1d[ml]) / max(float(np.dot(bm_tr[ml], bm_tr[ml])), 1e-8)
            )
        bm_tr_s = (beta_l[tr_lines_1d] * bm_tr).astype(np.float32)

        x_va_df, bm_va = make_v2_long_features(
            oof_s2[va_idx_l], oof_l2[va_idx_l], [p[va_idx_l] for p in base_list], tags,
            src_6_f[va_idx_l], lines_idx[va_idx_l], k_scored[va_idx_l], kd_base[va_idx_l],
            kd_base_diff[va_idx_l], mean_lnc_va[va_idx_l], min_lnc_va[va_idx_l],
            mean_c_va[va_idx_l], mean_rms_va[va_idx_l], base_tgt_500, base_diff_500,
            lm_resp_500, va_pref_id[va_idx_l], out_pref_id, same_fam_va[va_idx_l], n_pref_cats,
        )
        bm_va_s = (beta_l[va_lines_1d] * bm_va).astype(np.float32)

        dtrain = xgb.DMatrix(
            x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr],
            enable_categorical=True,
        )
        dval = xgb.DMatrix(x_va_df, base_margin=bm_va_s, enable_categorical=True)
        bst_x = xgb.train(xgb_params, dtrain, num_boost_round=args.n_trees)
        oof_xgb[va_m] = _row_zscore(
            bst_x.predict(dval).reshape(len(va_idx_l), len(scored_genes))
        )
        for k_g, v_g in bst_x.get_score(importance_type="total_gain").items():
            gain_accum[k_g] = gain_accum.get(k_g, 0.0) + float(v_g)
        if do_test and x_te_df is not None and bm_te is not None and te_lines_1d is not None and te_xgb_accum is not None:
            bm_te_s = (beta_l[te_lines_1d] * bm_te).astype(np.float32)
            dtest = xgb.DMatrix(x_te_df, base_margin=bm_te_s, enable_categorical=True)
            te_xgb_accum += _row_zscore(
                bst_x.predict(dtest).reshape(len(bundle.test_df), len(scored_genes))
            ) / 10.0
            del dtest
        del dtrain, dval, bst_x

        ltrain = lgb.Dataset(
            x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], init_score=bm_tr_s[valid_tr],
            free_raw_data=True,
        )
        bst_l = lgb.train(lgb_params, ltrain, num_boost_round=args.n_trees)
        oof_lgb[va_m] = _row_zscore(
            (bm_va_s + bst_l.predict(x_va_df)).reshape(len(va_idx_l), len(scored_genes))
        )
        if do_test and x_te_df is not None and bm_te is not None and te_lines_1d is not None and te_lgb_accum is not None:
            bm_te_s = (beta_l[te_lines_1d] * bm_te).astype(np.float32)
            te_lgb_accum += _row_zscore(
                (bm_te_s + bst_l.predict(x_te_df)).reshape(len(bundle.test_df), len(scored_genes))
            ) / 10.0
        del ltrain, bst_l, x_tr_df, x_va_df, src_6_f
        gc.collect()

        fold_bl = _row_zscore(0.5 * oof_xgb[va_m] + 0.5 * oof_lgb[va_m])
        s_t = score_predictions(
            y_va[va_m], fold_bl, [tg_va[i] for i in va_idx_l], scored_genes
        )
        print(
            f"  Fold {f:02d} ({time.perf_counter()-tf:4.1f}s): "
            f"S2={f_s2[f]:.5f} -> L3={s_t:.5f} ({s_t - f_s2[f]:+.5f})",
            flush=True,
        )

    oof_blend = _row_zscore(0.5 * oof_xgb + 0.5 * oof_lgb)
    mx = score_predictions(y_va, oof_xgb, tg_va, scored_genes)
    ml = score_predictions(y_va, oof_lgb, tg_va, scored_genes)
    mb, rb = score_predictions(y_va, oof_blend, tg_va, scored_genes, return_per_entry=True)
    wins_l2 = sum(1 for f in range(10) if float(rb[fold_ids == f].mean()) > float(r_l2[fold_ids == f].mean()))
    wins_s2 = sum(1 for f in range(10) if float(rb[fold_ids == f].mean()) > f_s2[f])
    pl = {ln: float(rb[lines_arr == ln].mean()) for ln in SCORED_LINES}

    print(f"\n=== Strict Nested 10-Fold Summary ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  Stage 1 (L2 Rich Gate)  : {m_l2:.5f}")
    print(f"  Stage 2 (+1D u_lm)      : {m_s2:.5f} (delta vs L2={m_s2 - m_l2:+.5f})")
    print(f"  Stage 3 XGB (t={args.n_trees:2d})      : {mx:.5f}")
    print(f"  Stage 3 LGB (t={args.n_trees:2d})      : {ml:.5f}")
    print(
        f"  Stage 3 50/50 Blend     : {mb:.5f} "
        f"(vs L2={mb - m_l2:+.5f} [{wins_l2}/10], vs S2={mb - m_s2:+.5f} [{wins_s2}/10]) | "
        f"{ {k: round(v, 4) for k, v in pl.items()} }"
    )

    tot_g = sum(gain_accum.values()) or 1.0
    print("\nTop 12 XGBoost features by total_gain:")
    for fn, gv in sorted(gain_accum.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {fn:20s}: {100.0 * gv / tot_g:5.2f}%")

    if do_test and args.save_sub and te_xgb_accum is not None and te_lgb_accum is not None:
        te_final = _row_zscore(0.5 * _row_zscore(te_xgb_accum) + 0.5 * _row_zscore(te_lgb_accum))
        out_path, report = write_test_submission(bundle, te_final, args.save_sub)
        print(f"\nSaved validated submission (NOT submitted): {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"curriculum_v2_3stage_t{args.n_trees}_{len(tags)}models",
                model_family="Curriculum3StageXGBLGB",
                cv_scheme="cross_line_10fold",
                cv_pearson=mb,
                script="scripts/level3_curriculum_v2.py",
                notes=f"tags={tags}; l2_gate={args.l2_gate}; l2_ulm={args.l2_ulm}; t={args.n_trees}; per_line={pl}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=mb,
                notes=f"curriculum_v2_3stage_{len(tags)}m_t{args.n_trees}; constant_rows={report['n_constant_rows']}",
            )


if __name__ == "__main__":
    main()

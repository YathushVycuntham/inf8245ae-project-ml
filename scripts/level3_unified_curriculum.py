"""Unified Strictly In-Curriculum 3-Stage Pipeline (Rich L2 + 1D u_lm + 3-Family Stage 3).

100% strictly within INF8245AE Lectures 1-12 (zero diffusion / flow matching):
  - Stage 1 (Level-2 Rich Context-Gated Simplex Stack, Lectures 9-11):
      Softmax gating over base models using k_scored, baseline expression, epistemic
      disagreement, source-line presence masks, and biological fitness z(log1p(n_cells)).
  - Stage 2 (Exact-Pearson 1D u_lm Subspace Corrector, Lectures 1-2, 6):
      Regularized L-BFGS-B linear correction along the known line_mean_response axis u_l
      fixing row-normalized target asymmetry and n_cells fitness calibration.
  - Stage 3 (Tri-Family Meta-Ensemble with OOF<->Test Disagreement Parity):
      * 3A: Assignment-3 to_long XGBoost with inner-OOF dynamic per-entry beta_hat_i = E[rho_i]
            base-margin scaling (Ridge + HistGBDT, Lectures 2, 8-9).
      * 3B: Assignment-3 to_long LightGBM with identical dynamic beta_hat_i base margin.
      * 3C: Direct-Pearson Gene-Shared DeepSets Residual MLP (~15k params, Lectures 6-7)
            optimizing exact masked entry-wise Pearson correlation over all 500 genes
            jointly with global & u_lm-weighted context pooling.
      * Final Blend: Nested 10-fold per-line 3-weight simplex over (3A, 3B, 3C).

Fixes the -18.5% OOF->Test epistemic disagreement covariate shift by log-z-scoring all
cross-model disagreement features per (split, cell_line). Memory-safe (< 3.5 GB RAM).
"""

from __future__ import annotations

import argparse
import gc
import math
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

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
from scripts.level3_curriculum_v2 import (
    ALL_LINES,
    SCORED_LINES,
    TAG_TO_SUBFILE,
    _extract_prefix,
    _summarize_src_bio,
    compute_source_bio_features,
    fit_apply_1d_ulm_pearson,
)

DEFAULT_TAGS_12: list[str] = [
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
    "step30_cpu_multiview_gp_source_only",
]


def _z_log_by_line(arr: np.ndarray, lines_arr: np.ndarray) -> np.ndarray:
    """Log-z-score positive epistemic disagreement per cell line for OOF<->Test parity."""
    out = np.zeros_like(arr, dtype=np.float32)
    for ln in SCORED_LINES:
        ml = lines_arr == ln
        if not np.any(ml):
            continue
        v = np.log(np.maximum(arr[ml].astype(np.float64), 1e-5))
        out[ml] = ((v - float(v.mean())) / max(float(v.std()), 1e-6)).astype(np.float32)
    return out


def _compute_aligned_disagreement(
    base_list: list[np.ndarray], tags: list[str], lines_arr: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute per-(split, line) distribution-aligned disagreement matrices."""
    all_st = np.stack([p.astype(np.float32) for p in base_list], axis=0)
    nn_idx = [i for i, t in enumerate(tags) if "gpu_" in t]
    nn_st = all_st[nn_idx] if nn_idx else all_st

    std_nn = np.std(nn_st, axis=0)
    std_all = np.std(all_st, axis=0)
    rng_nn = np.max(nn_st, axis=0) - np.min(nn_st, axis=0)
    row_std_nn = np.mean(std_nn, axis=1)
    row_std_all = np.mean(std_all, axis=1)
    row_rng_nn = np.mean(rng_nn, axis=1)

    res = {
        "std_nn_z": _z_log_by_line(std_nn, lines_arr),
        "std_all_z": _z_log_by_line(std_all, lines_arr),
        "rng_nn_z": _z_log_by_line(rng_nn, lines_arr),
        "row_std_nn_z": _z_log_by_line(row_std_nn, lines_arr),
        "row_std_all_z": _z_log_by_line(row_std_all, lines_arr),
        "row_rng_nn_z": _z_log_by_line(row_rng_nn, lines_arr),
    }
    del all_st, nn_st
    return res


def _build_rho_features(
    dis: dict[str, np.ndarray],
    c_s2: np.ndarray,
    c_std_m_z: np.ndarray,
    k_scored: np.ndarray,
    src_has: np.ndarray,
    mean_lnc: np.ndarray,
    min_lnc: np.ndarray,
    mean_rms: np.ndarray,
    kd_base: np.ndarray,
    kd_base_diff: np.ndarray,
) -> np.ndarray:
    return np.hstack(
        [
            dis["row_std_nn_z"][:, None],
            dis["row_std_all_z"][:, None],
            dis["row_rng_nn_z"][:, None],
            c_std_m_z[:, None],
            np.abs(c_s2),
            c_s2,
            (k_scored == 1).astype(np.float64)[:, None],
            (k_scored == 3).astype(np.float64)[:, None],
            src_has,
            mean_lnc,
            min_lnc,
            mean_rms,
            kd_base[:, None],
            kd_base_diff[:, None],
        ]
    ).astype(np.float64)


def _make_aligned_long_df(
    p_s2: np.ndarray,
    p_l2: np.ndarray,
    base_list: list[np.ndarray],
    tags: list[str],
    dis: dict[str, np.ndarray],
    beta_row: np.ndarray,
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
    same_fam: np.ndarray,
    n_pref_cats: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    n, g_n = p_s2.shape
    ps = p_s2.astype(np.float32)
    pl2 = p_l2.astype(np.float32)

    tag_map = {t: base_list[i].astype(np.float32) for i, t in enumerate(tags)}
    p_ridge = tag_map.get("step2_cross_line_ridge_source_only", pl2)
    gp_list = [tag_map[t] for t in tags if "gp_" in t]
    p_gp = np.mean(gp_list, axis=0).astype(np.float32) if gp_list else pl2
    p_s30 = tag_map.get("step30_cpu_multiview_gp_source_only", p_gp)
    raw_list = [tag_map[t] for t in tags if "raw6546" in t]
    p_raw = np.mean(raw_list, axis=0).astype(np.float32) if raw_list else pl2
    moe_list = [tag_map[t] for t in tags if "moe" in t]
    p_moe = np.mean(moe_list, axis=0).astype(np.float32) if moe_list else pl2
    div_list = [tag_map[t] for t in tags if ("iter" in t or "poe" in t or "flow" in t)]
    p_div = np.mean(div_list, axis=0).astype(np.float32) if div_list else p_raw
    perc_list = [tag_map[t] for t in tags if "perceiver" in t]
    p_perc = np.mean(perc_list, axis=0).astype(np.float32) if perc_list else ps
    rf_list = [tag_map[t] for t in tags if "rectified_flow" in t]
    p_rf = np.mean(rf_list, axis=0).astype(np.float32) if rf_list else p_div
    gg_list = [tag_map[t] for t in tags if "gene_graph" in t]
    p_gg = np.mean(gg_list, axis=0).astype(np.float32) if gg_list else ps
    sm_list = [tag_map[t] for t in tags if "sign_mag" in t]
    p_sm = np.mean(sm_list, axis=0).astype(np.float32) if sm_list else ps
    dir_list = [tag_map[t] for t in tags if "dirichlet" in t]
    p_dir = np.mean(dir_list, axis=0).astype(np.float32) if dir_list else ps

    s_cnt = (~np.isnan(src_6)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_mean = np.where(
            s_cnt > 0, np.nansum(src_6, axis=1) / np.maximum(s_cnt, 1), np.nan
        ).astype(np.float32)
        s_std = np.where(s_cnt >= 2, np.nanstd(src_6, axis=1), np.nan).astype(np.float32)

    bt = base_tgt_500[lines_idx].astype(np.float32)
    bd = base_diff_500[lines_idx].astype(np.float32)
    lm = lm_resp_500[lines_idx].astype(np.float32)
    mlnc_rep = np.repeat(mean_lnc.ravel().astype(np.float32), g_n)

    cols: dict[str, object] = {
        "p_s2": ps.ravel(),
        "p_s2_abs": np.abs(ps).ravel(),
        "ulm_shift": (ps - pl2).ravel(),
        "beta_hat": np.repeat(beta_row.astype(np.float32), g_n),
        "p_ridge": p_ridge.ravel(),
        "p_gp": p_gp.ravel(),
        "p_s30": p_s30.ravel(),
        "p_raw": p_raw.ravel(),
        "p_moe": p_moe.ravel(),
        "p_div": p_div.ravel(),
        "p_perc": p_perc.ravel(),
        "p_rf": p_rf.ravel(),
        "p_gg": p_gg.ravel(),
        "p_sm": p_sm.ravel(),
        "p_dir": p_dir.ravel(),
        "diff_perc_s2": (p_perc - ps).ravel(),
        "diff_rf_s2": (p_rf - ps).ravel(),
        "diff_gg_s2": (p_gg - ps).ravel(),
        "diff_sm_s2": (p_sm - ps).ravel(),
        "diff_dir_s2": (p_dir - ps).ravel(),
        "std_nn_z": dis["std_nn_z"].ravel(),
        "std_all_z": dis["std_all_z"].ravel(),
        "rng_nn_z": dis["rng_nn_z"].ravel(),
        "row_std_nn_z": np.repeat(dis["row_std_nn_z"], g_n),
        "diff_moe_raw": (p_moe - p_raw).ravel(),
        "diff_div_moe": (p_div - p_moe).ravel(),
        "diff_gp_s2": (p_gp - ps).ravel(),
        "diff_s30_s2": (p_s30 - ps).ravel(),
        "diff_s2_ridge": (ps - p_ridge).ravel(),
        "source_mean": s_mean.ravel(),
        "source_std": s_std.ravel(),
        "source_cnt": s_cnt.astype(np.float32).ravel(),
        "baseline_target": bt.ravel(),
        "baseline_diff": bd.ravel(),
        "line_mean_resp": lm.ravel(),
        "lm_x_lnc": (lm.ravel() * mlnc_rep).astype(np.float32),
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

    return pd.DataFrame(cols), ps.ravel()


class DirectPearsonGeneRefiner(nn.Module):
    """Gene-Shared Residual MLP trained on Hybrid Pearson + MSE around beta_hat * p0."""

    def __init__(self, f_dim: int, n_genes: int = 500, n_lines: int = 4) -> None:
        super().__init__()
        self.g_emb = nn.Embedding(n_genes, 12)
        self.l_emb = nn.Embedding(n_lines, 6)
        self.net = nn.Sequential(
            nn.Linear(f_dim + 12 + 6, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, x: torch.Tensor, p0: torch.Tensor, beta: torch.Tensor, line_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, g_n, _ = x.shape
        g_ids = torch.arange(g_n, device=x.device).unsqueeze(0).expand(bsz, g_n)
        ge = self.g_emb(g_ids)
        le = self.l_emb(line_id).unsqueeze(1).expand(bsz, g_n, -1)
        delta = self.net(torch.cat([x, ge, le], dim=-1)).squeeze(-1)
        return p0 * beta[:, None] + delta, delta


def _pearson_loss_torch(pred: torch.Tensor, yt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m_sum = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    pm = (pred * mask).sum(dim=1, keepdim=True) / m_sum
    pc = (pred - pm) * mask
    r = (pc * yt).sum(dim=1) / torch.sqrt(
        (pc * pc).sum(dim=1).clamp(min=1e-6) * (yt * yt).sum(dim=1).clamp(min=1e-6)
    )
    return (1.0 - r).mean()


def _build_mlp_static_tensor(
    p_s2: np.ndarray,
    p_l2: np.ndarray,
    base_list: list[np.ndarray],
    dis: dict[str, np.ndarray],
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
    same_fam: np.ndarray,
) -> np.ndarray:
    g_n = p_s2.shape[1]
    lm = lm_resp_500[lines_idx].astype(np.float32)
    mlnc = np.repeat(mean_lnc.astype(np.float32), g_n, axis=1)
    feats = [
        p_s2.astype(np.float32),
        np.abs(p_s2).astype(np.float32),
        (p_s2 - p_l2).astype(np.float32),
        *[p.astype(np.float32) for p in base_list],
        dis["std_nn_z"],
        dis["std_all_z"],
        dis["rng_nn_z"],
        np.repeat(dis["row_std_nn_z"][:, None], g_n, axis=1),
        base_tgt_500[lines_idx].astype(np.float32),
        base_diff_500[lines_idx].astype(np.float32),
        lm,
        lm * mlnc,
        mlnc,
        np.repeat(min_lnc.astype(np.float32), g_n, axis=1),
        np.repeat(mean_c.astype(np.float32), g_n, axis=1),
        np.repeat(mean_rms.astype(np.float32), g_n, axis=1),
        np.repeat(k_scored.astype(np.float32)[:, None], g_n, axis=1),
        np.repeat(kd_base.astype(np.float32)[:, None], g_n, axis=1),
        np.repeat(kd_base_diff.astype(np.float32)[:, None], g_n, axis=1),
        same_fam.astype(np.float32),
    ]
    return np.stack(feats, axis=-1)


def _concat_src_for_mlp(feat_static: np.ndarray, src_6: np.ndarray) -> np.ndarray:
    s_cnt = (~np.isnan(src_6)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s_mean = np.where(
            s_cnt > 0, np.nansum(src_6, axis=1) / np.maximum(s_cnt, 1), 0.0
        ).astype(np.float32)
        s_std = np.where(s_cnt >= 2, np.nanstd(src_6, axis=1), 0.0).astype(np.float32)
    s_valid = (s_cnt > 0).astype(np.float32)
    src_fill = np.nan_to_num(src_6, nan=0.0).astype(np.float32).transpose(0, 2, 1)
    return np.concatenate(
        [feat_static, s_mean[:, :, None], s_std[:, :, None], s_valid[:, :, None], src_fill], axis=-1
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Strictly In-Curriculum 3-Stage Pipeline.")
    parser.add_argument("--tags", nargs="+", default=DEFAULT_TAGS_12)
    parser.add_argument("--l2-gate", type=float, default=0.30)
    parser.add_argument("--l2-ulm", type=float, default=0.002)
    parser.add_argument("--n-trees", type=int, default=200)
    parser.add_argument("--mlp-seeds", type=int, default=2)
    parser.add_argument("--mlp-epochs", type=int, default=20)
    parser.add_argument("--mlp-mode", choices=("hybrid", "pure", "quad"), default="hybrid")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--save-oof", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(6)
    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()

    tags = list(args.tags)
    print(f"=== Unified Strictly In-Curriculum 3-Stage Pipeline ({len(tags)} models) ===", flush=True)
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
    lines_idx = np.array([sc_l2i[str(ln)] for ln in lines_arr], dtype=np.int64)
    full_folds = np.full(len(bundle.meta), -1, dtype=np.int64)
    full_folds[val_idx] = fold_ids
    y500_all = bundle.x_all[:, bundle.context.scored_col_idx]

    # Biological baselines & line-mean axes
    b_df = bundle.context.baseline_df.set_index("line")[gene_cols]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    g2c = {g: i for i, g in enumerate(gene_cols)}
    sc_idx = bundle.context.scored_col_idx
    base_tgt_500 = np.vstack([b_log[ln][sc_idx] for ln in SCORED_LINES])
    base_diff_500 = base_tgt_500 - np.mean([b_log[ln][sc_idx] for ln in ALL_LINES], axis=0)[None, :]
    lm_df = bundle.context.line_mean_df.set_index("line")[gene_cols]
    lm_resp_500 = np.vstack(
        [np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64)[sc_idx], nan=0.0) for ln in SCORED_LINES]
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
    same_fam_va = np.array([[(vp != "" and vp == op) for op in out_prefs] for vp in va_prefs], dtype=bool)

    n_va = len(val_idx)
    src_has_va = np.zeros((n_va, 6), dtype=np.float64)
    src_lnc_va = np.zeros((n_va, 6), dtype=np.float64)
    src_c_va = np.zeros((n_va, 6), dtype=np.float64)
    src_rms_va = np.zeros((n_va, 6), dtype=np.float64)
    for f in range(10):
        va_m = fold_ids == f
        pool_m = full_folds != f
        sh, sl, sc_, sr = compute_source_bio_features(
            lines_arr[va_m], meta_va["target_gene"].to_numpy()[va_m],
            bundle.meta.loc[pool_m], y500_all[pool_m], u_lm_500,
        )
        src_has_va[va_m], src_lnc_va[va_m], src_c_va[va_m], src_rms_va[va_m] = sh, sl, sc_, sr
    mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va = _summarize_src_bio(
        src_has_va, src_lnc_va, src_c_va, src_rms_va
    )

    # === STAGE 1: Level-2 Rich Context-Gated Simplex Stack ===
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
    print(f"Stage 1 (L2 Rich Gate): {m_l2:.5f}", flush=True)

    # Standardized masked target
    g2i_sc = {g: i for i, g in enumerate(scored_genes)}
    y_mask = ~np.isnan(y_va)
    for ri, tg in enumerate(tg_va):
        si = g2i_sc.get(tg)
        if si is not None:
            y_mask[ri, si] = False
    y_cnt = np.maximum(y_mask.sum(axis=1, keepdims=True), 1)
    y_zero = np.where(y_mask, y_va, 0.0)
    y_c = np.where(y_mask, y_zero - y_zero.sum(axis=1, keepdims=True) / y_cnt, 0.0)
    y_std = np.sqrt(np.sum(y_c * y_c, axis=1, keepdims=True) / y_cnt)
    y_tz_zero = np.where(y_mask, y_c / np.maximum(y_std, 1e-6), 0.0)
    y_tz_nan = np.where(y_mask, y_tz_zero, np.nan).astype(np.float32)

    # === STAGE 2: Exact-Pearson 1D u_lm Fitness Subspace Corrector ===
    u_mat_va = np.vstack([u_lm_500[str(ln)] for ln in lines_arr])
    c_models_va = np.column_stack([np.sum(p * u_mat_va, axis=1) for p in base_list])
    x_u_va = np.hstack(
        [
            src_lnc_va, mean_lnc_va, min_lnc_va, src_c_va, mean_c_va, src_rms_va, mean_rms_va,
            src_has_va, b6_va,
            (k_scored == 1).astype(np.float64)[:, None],
            (k_scored == 3).astype(np.float64)[:, None],
            np.sum(oof_l2 * u_mat_va, axis=1, keepdims=True),
            c_models_va,
        ]
    )
    oof_s2 = np.zeros_like(oof_l2)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            oof_s2[va], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr], y_tz_zero[tr], y_mask[tr], x_u_va[tr],
                oof_l2[va], x_u_va[va], u_lm_500[ln], l2_u=args.l2_ulm,
            )
    m_s2, r_s2 = score_predictions(y_va, oof_s2, tg_va, scored_genes, return_per_entry=True)
    print(f"Stage 2 (+1D u_lm):     {m_s2:.5f} (delta={m_s2 - m_l2:+.5f})", flush=True)

    # Distribution-aligned disagreement & rho_hat features on OOF
    dis_va = _compute_aligned_disagreement(base_list, tags, lines_arr)
    c_s2_va = np.sum(oof_s2 * u_mat_va, axis=1, keepdims=True)
    c_std_va_z = _z_log_by_line(np.std(c_models_va, axis=1), lines_arr)
    x_rho_va = _build_rho_features(
        dis_va, c_s2_va, c_std_va_z, k_scored, src_has_va,
        mean_lnc_va, min_lnc_va, mean_rms_va, kd_base, kd_base_diff,
    )
    mlp_static_va = _build_mlp_static_tensor(
        oof_s2, oof_l2, base_list, dis_va, lines_idx, k_scored, kd_base, kd_base_diff,
        mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va,
        base_tgt_500, base_diff_500, lm_resp_500, same_fam_va,
    )

    # Prepare Test predictions for Stages 1, 2, and Stage-3 inputs
    do_test = (not args.skip_test) and (args.save_sub is not None)
    te_s2 = te_l2 = te_list = dis_te = x_rho_te = src_6_te = None
    te_lines_idx = k_te = kd_base_te = kd_base_diff_te = None
    mean_lnc_te = min_lnc_te = mean_c_te = mean_rms_te = te_pref_id = same_fam_te = None
    x_mlp_te_np = u_mat_te_f32 = None
    if do_test:
        te_list = [
            _row_zscore(
                pd.read_csv(sub_dir / TAG_TO_SUBFILE[t])[scored_genes].to_numpy(dtype=np.float64)
            )
            for t in tags
        ]
        te_lines = bundle.test_df["line"].to_numpy()
        te_genes = bundle.test_df["target_gene"].to_numpy()
        te_lines_idx = np.array([sc_l2i[str(ln)] for ln in te_lines], dtype=np.int64)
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
        u_mat_te_f32 = u_mat_te.astype(np.float32)
        c_models_te = np.column_stack([np.sum(p * u_mat_te, axis=1) for p in te_list])
        x_u_te = np.hstack(
            [
                src_lnc_te, mean_lnc_te, min_lnc_te, src_c_te, mean_c_te, src_rms_te, mean_rms_te,
                src_has_te, b6_te,
                (k_te == 1).astype(np.float64)[:, None],
                (k_te == 3).astype(np.float64)[:, None],
                np.sum(te_l2 * u_mat_te, axis=1, keepdims=True),
                c_models_te,
            ]
        )
        te_s2 = np.zeros_like(te_l2)
        for ln in SCORED_LINES:
            tr_l = lines_arr == ln
            te_l = te_lines == ln
            te_s2[te_l], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr_l], y_tz_zero[tr_l], y_mask[tr_l], x_u_va[tr_l],
                te_l2[te_l], x_u_te[te_l], u_lm_500[ln], l2_u=args.l2_ulm,
            )

        dis_te = _compute_aligned_disagreement(te_list, tags, te_lines)
        c_s2_te = np.sum(te_s2 * u_mat_te, axis=1, keepdims=True)
        c_std_te_z = _z_log_by_line(np.std(c_models_te, axis=1), te_lines)
        x_rho_te = _build_rho_features(
            dis_te, c_s2_te, c_std_te_z, k_te, src_has_te,
            mean_lnc_te, min_lnc_te, mean_rms_te, kd_base_te, kd_base_diff_te,
        )
        te_prefs = [_extract_prefix(s) for s in bundle.test_df["target_symbol"].astype(str)]
        te_pref_id = np.array([p2id.get(p, 0) for p in te_prefs], dtype=np.int32)
        same_fam_te = np.array(
            [[(tp != "" and tp == op) for op in out_prefs] for tp in te_prefs], dtype=bool
        )
        src_6_te = build_source_500(te_lines, te_genes, bundle.meta, y500_all)
        mlp_static_te = _build_mlp_static_tensor(
            te_s2, te_l2, te_list, dis_te, te_lines_idx, k_te, kd_base_te, kd_base_diff_te,
            mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te,
            base_tgt_500, base_diff_500, lm_resp_500, same_fam_te,
        )
        x_mlp_te_np = _concat_src_for_mlp(mlp_static_te, src_6_te)
        del mlp_static_te
        gc.collect()

    # === STAGE 3: Meta-Ensemble (XGB + LGB + Direct-Pearson Residual MLP(s)) ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_hybrid = args.mlp_mode in ("hybrid", "quad")
    use_pure = args.mlp_mode in ("pure", "quad")
    oof_xgb = np.zeros_like(oof_s2)
    oof_lgb = np.zeros_like(oof_s2)
    oof_mlp = np.zeros_like(oof_s2)
    oof_mlp_pure = np.zeros_like(oof_s2) if use_pure else None
    te_xgb = np.zeros_like(te_s2) if do_test else None
    te_lgb = np.zeros_like(te_s2) if do_test else None
    te_mlp = np.zeros_like(te_s2) if do_test else None
    te_mlp_pure = np.zeros_like(te_s2) if (do_test and use_pure) else None

    xgb_params = {
        "tree_method": "hist",
        "objective": "reg:squarederror",
        "learning_rate": 0.025,
        "max_depth": 4,
        "min_child_weight": 1000,
        "subsample": 0.75,
        "colsample_bytree": 0.70,
        "reg_lambda": 60.0,
        "reg_alpha": 2.0,
        "max_cat_to_onehot": 4,
        "max_cat_threshold": 32,
        "nthread": 4,
        "seed": 42,
    }
    lgb_params = {
        "objective": "regression",
        "learning_rate": 0.025,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 1000,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.70,
        "reg_lambda": 60.0,
        "reg_alpha": 2.0,
        "min_data_per_group": 200,
        "cat_smooth": 50.0,
        "n_jobs": 4,
        "verbose": -1,
        "seed": 42,
    }

    u_mat_va_f32 = u_mat_va.astype(np.float32)
    y_tz_zero_f32 = y_tz_zero.astype(np.float32)
    y_mask_f32 = y_mask.astype(np.float32)

    for f in range(10):
        tf = time.perf_counter()
        va_m = fold_ids == f
        tr_m = ~va_m
        pool_m = full_folds != f
        src_6_f = build_source_500(
            lines_arr, meta_va["target_gene"].to_numpy(), bundle.meta.loc[pool_m], y500_all[pool_m]
        )
        tr_idx = np.where(tr_m)[0]
        va_idx_l = np.where(va_m)[0]

        # Inner-OOF dynamic per-entry beta_hat_i = E[rho_i] (Ridge + HistGBDT)
        beta_tr_row = np.zeros(len(tr_idx), dtype=np.float64)
        beta_va_row = np.zeros(len(va_idx_l), dtype=np.float64)
        beta_te_row = np.zeros(len(bundle.test_df), dtype=np.float64) if do_test else None
        for l_i in range(4):
            m_tr_l = lines_idx[tr_idx] == l_i
            m_va_l = lines_idx[va_idx_l] == l_i
            xtr_r = x_rho_va[tr_idx[m_tr_l]]
            xva_r = x_rho_va[va_idx_l[m_va_l]]
            ytr_r = r_s2[tr_idx[m_tr_l]]
            mu_r = xtr_r.mean(axis=0, keepdims=True)
            sd_r = np.maximum(xtr_r.std(axis=0, keepdims=True), 1e-6)
            xtr_s, xva_s = (xtr_r - mu_r) / sd_r, (xva_r - mu_r) / sd_r

            reg = Ridge(alpha=50.0).fit(xtr_s, ytr_r)
            hgb = HistGradientBoostingRegressor(
                max_iter=80, max_depth=3, learning_rate=0.05,
                min_samples_leaf=40, l2_regularization=20.0, random_state=42,
            ).fit(xtr_s, ytr_r)
            beta_va_row[m_va_l] = np.clip(0.5 * reg.predict(xva_s) + 0.5 * hgb.predict(xva_s), 0.15, 0.95)
            if do_test and beta_te_row is not None and x_rho_te is not None and te_lines_idx is not None:
                m_te_l = te_lines_idx == l_i
                xte_s = (x_rho_te[m_te_l] - mu_r) / sd_r
                beta_te_row[m_te_l] = np.clip(
                    0.5 * reg.predict(xte_s) + 0.5 * hgb.predict(xte_s), 0.15, 0.95
                )

            f_sub = fold_ids[tr_idx[m_tr_l]]
            b_in = np.zeros(len(ytr_r), dtype=np.float64)
            for fi in np.unique(f_sub):
                mi_va = f_sub == fi
                mi_tr = ~mi_va
                r_in = Ridge(alpha=50.0).fit(xtr_s[mi_tr], ytr_r[mi_tr])
                h_in = HistGradientBoostingRegressor(
                    max_iter=80, max_depth=3, learning_rate=0.05,
                    min_samples_leaf=40, l2_regularization=20.0, random_state=42,
                ).fit(xtr_s[mi_tr], ytr_r[mi_tr])
                b_in[mi_va] = np.clip(
                    0.5 * r_in.predict(xtr_s[mi_va]) + 0.5 * h_in.predict(xtr_s[mi_va]), 0.15, 0.95
                )
            beta_tr_row[m_tr_l] = b_in

        # Build aligned to_long tables for 3A (XGB) and 3B (LGB)
        dis_tr_sl = {k: v[tr_idx] for k, v in dis_va.items()}
        dis_va_sl = {k: v[va_idx_l] for k, v in dis_va.items()}
        x_tr_df, bm_tr = _make_aligned_long_df(
            oof_s2[tr_idx], oof_l2[tr_idx], [p[tr_idx] for p in base_list], tags, dis_tr_sl,
            beta_tr_row, src_6_f[tr_idx], lines_idx[tr_idx], k_scored[tr_idx], kd_base[tr_idx],
            kd_base_diff[tr_idx], mean_lnc_va[tr_idx], min_lnc_va[tr_idx], mean_c_va[tr_idx],
            mean_rms_va[tr_idx], base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[tr_idx],
            same_fam_va[tr_idx], n_pref_cats,
        )
        x_va_df, bm_va = _make_aligned_long_df(
            oof_s2[va_idx_l], oof_l2[va_idx_l], [p[va_idx_l] for p in base_list], tags, dis_va_sl,
            beta_va_row, src_6_f[va_idx_l], lines_idx[va_idx_l], k_scored[va_idx_l], kd_base[va_idx_l],
            kd_base_diff[va_idx_l], mean_lnc_va[va_idx_l], min_lnc_va[va_idx_l], mean_c_va[va_idx_l],
            mean_rms_va[va_idx_l], base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[va_idx_l],
            same_fam_va[va_idx_l], n_pref_cats,
        )
        bm_tr_s = (np.repeat(beta_tr_row, 500) * bm_tr).astype(np.float32)
        bm_va_s = (np.repeat(beta_va_row, 500) * bm_va).astype(np.float32)
        y_tr_1d = y_tz_nan[tr_idx].ravel()
        valid_tr = ~np.isnan(y_tr_1d)

        x_te_df = bm_te_s = None
        if do_test and te_s2 is not None and te_l2 is not None and te_list is not None and dis_te is not None and beta_te_row is not None and src_6_te is not None and te_lines_idx is not None and k_te is not None and kd_base_te is not None and kd_base_diff_te is not None and mean_lnc_te is not None and min_lnc_te is not None and mean_c_te is not None and mean_rms_te is not None and te_pref_id is not None and same_fam_te is not None:
            x_te_df, bm_te = _make_aligned_long_df(
                te_s2, te_l2, te_list, tags, dis_te, beta_te_row, src_6_te, te_lines_idx,
                k_te, kd_base_te, kd_base_diff_te, mean_lnc_te, min_lnc_te, mean_c_te,
                mean_rms_te, base_tgt_500, base_diff_500, lm_resp_500, te_pref_id,
                same_fam_te, n_pref_cats,
            )
            bm_te_s = (np.repeat(beta_te_row, 500) * bm_te).astype(np.float32)

        # 3A: XGBoost
        dtr = xgb.DMatrix(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr], enable_categorical=True)
        dva = xgb.DMatrix(x_va_df, base_margin=bm_va_s, enable_categorical=True)
        bx = xgb.train(xgb_params, dtr, num_boost_round=args.n_trees)
        oof_xgb[va_m] = _row_zscore(bx.predict(dva).reshape(len(va_idx_l), 500))
        if do_test and x_te_df is not None and bm_te_s is not None and te_xgb is not None:
            dte = xgb.DMatrix(x_te_df, base_margin=bm_te_s, enable_categorical=True)
            te_xgb += _row_zscore(bx.predict(dte).reshape(len(bundle.test_df), 500)) / 10.0
            del dte
        del dtr, dva, bx

        # 3B: LightGBM
        ltr = lgb.Dataset(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], init_score=bm_tr_s[valid_tr], free_raw_data=True)
        bl = lgb.train(lgb_params, ltr, num_boost_round=args.n_trees)
        oof_lgb[va_m] = _row_zscore((bm_va_s + bl.predict(x_va_df)).reshape(len(va_idx_l), 500))
        if do_test and x_te_df is not None and bm_te_s is not None and te_lgb is not None:
            te_lgb += _row_zscore((bm_te_s + bl.predict(x_te_df)).reshape(len(bundle.test_df), 500)) / 10.0
        del ltr, bl, x_tr_df, x_va_df, x_te_df
        gc.collect()

        # 3C: Beta-Scaled Hybrid Pearson+MSE Gene-Shared Residual MLP
        x_mlp_f = _concat_src_for_mlp(mlp_static_va, src_6_f)
        mu_m = x_mlp_f[tr_m].mean(axis=(0, 1), keepdims=True)
        sd_m = np.maximum(x_mlp_f[tr_m].std(axis=(0, 1), keepdims=True), 1e-5)
        x_tr_t = torch.from_numpy(np.clip((x_mlp_f[tr_m] - mu_m) / sd_m, -5.0, 5.0))
        x_va_t = torch.from_numpy(np.clip((x_mlp_f[va_m] - mu_m) / sd_m, -5.0, 5.0))
        p_tr_t = torch.from_numpy(oof_s2[tr_m].astype(np.float32))
        p_va_t = torch.from_numpy(oof_s2[va_m].astype(np.float32))
        b_tr_t = torch.from_numpy(beta_tr_row.astype(np.float32))
        b_va_t = torch.from_numpy(beta_va_row.astype(np.float32))
        l_tr_t = torch.from_numpy(lines_idx[tr_m])
        l_va_t = torch.from_numpy(lines_idx[va_m])
        y_tr_t = torch.from_numpy(y_tz_zero_f32[tr_m])
        m_tr_t = torch.from_numpy(y_mask_f32[tr_m])

        x_te_t = p_te_t = b_te_t = l_te_t = None
        if do_test and x_mlp_te_np is not None and te_s2 is not None and te_lines_idx is not None and beta_te_row is not None:
            x_te_t = torch.from_numpy(np.clip((x_mlp_te_np - mu_m) / sd_m, -5.0, 5.0))
            p_te_t = torch.from_numpy(te_s2.astype(np.float32))
            b_te_t = torch.from_numpy(beta_te_row.astype(np.float32))
            l_te_t = torch.from_numpy(te_lines_idx)

        def _train_mlp_head(pure_pearson: bool) -> tuple[np.ndarray, np.ndarray | None]:
            b_tr_use = torch.ones_like(b_tr_t) if pure_pearson else b_tr_t
            b_va_use = torch.ones_like(b_va_t) if pure_pearson else b_va_t
            b_te_use = (torch.ones_like(b_te_t) if pure_pearson else b_te_t) if b_te_t is not None else None
            va_m_seeds, te_m_seeds = [], []
            for s_i in range(args.mlp_seeds):
                torch.manual_seed(42 + f * 10 + s_i * 101)
                net = DirectPearsonGeneRefiner(x_tr_t.shape[-1]).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=0.05)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.mlp_epochs)
                n_tr = len(x_tr_t)
                for _ in range(args.mlp_epochs):
                    net.train()
                    perm = torch.randperm(n_tr)
                    for st in range(0, n_tr, 128):
                        idx = perm[st : st + 128]
                        opt.zero_grad(set_to_none=True)
                        pred, delta = net(
                            x_tr_t[idx].to(device), p_tr_t[idx].to(device),
                            b_tr_use[idx].to(device), l_tr_t[idx].to(device),
                        )
                        yt_b = y_tr_t[idx].to(device)
                        mt_b = m_tr_t[idx].to(device)
                        if pure_pearson:
                            loss = _pearson_loss_torch(pred, yt_b, mt_b) + 0.02 * (delta * delta).mean()
                        else:
                            mse = (((pred - yt_b) ** 2) * mt_b).sum() / mt_b.sum().clamp(min=1.0)
                            loss = 0.5 * _pearson_loss_torch(pred, yt_b, mt_b) + 0.5 * mse + 0.02 * (delta * delta).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                    sched.step()
                net.eval()
                with torch.no_grad():
                    va_pred = net(
                        x_va_t.to(device), p_va_t.to(device), b_va_use.to(device), l_va_t.to(device)
                    )[0].cpu().numpy().astype(np.float64)
                    va_m_seeds.append(_row_zscore(va_pred))
                    if do_test and x_te_t is not None and p_te_t is not None and b_te_use is not None and l_te_t is not None:
                        chunks = []
                        for cs in range(0, len(x_te_t), 512):
                            ce = min(cs + 512, len(x_te_t))
                            chunks.append(
                                net(
                                    x_te_t[cs:ce].to(device), p_te_t[cs:ce].to(device),
                                    b_te_use[cs:ce].to(device), l_te_t[cs:ce].to(device),
                                )[0].cpu().numpy().astype(np.float64)
                            )
                        te_m_seeds.append(_row_zscore(np.vstack(chunks)))
            va_out = _row_zscore(np.mean(va_m_seeds, axis=0))
            te_out = _row_zscore(np.mean(te_m_seeds, axis=0)) if te_m_seeds else None
            return va_out, te_out

        if use_hybrid:
            va_h, te_h = _train_mlp_head(pure_pearson=False)
            oof_mlp[va_m] = va_h
            if do_test and te_mlp is not None and te_h is not None:
                te_mlp += te_h / 10.0
        if use_pure and oof_mlp_pure is not None:
            va_p, te_p = _train_mlp_head(pure_pearson=True)
            oof_mlp_pure[va_m] = va_p
            if do_test and te_mlp_pure is not None and te_p is not None:
                te_mlp_pure += te_p / 10.0
            if not use_hybrid:
                oof_mlp[va_m] = va_p
                if do_test and te_mlp is not None and te_p is not None:
                    te_mlp += te_p / 10.0

        del x_mlp_f, x_tr_t, x_va_t, x_te_t, src_6_f
        gc.collect()

        tg_f = [tg_va[i] for i in va_idx_l]
        sx = score_predictions(y_va[va_m], oof_xgb[va_m], tg_f, scored_genes)
        sl = score_predictions(y_va[va_m], oof_lgb[va_m], tg_f, scored_genes)
        sm = score_predictions(y_va[va_m], oof_mlp[va_m], tg_f, scored_genes)
        if args.mlp_mode == "quad" and oof_mlp_pure is not None:
            sp = score_predictions(y_va[va_m], oof_mlp_pure[va_m], tg_f, scored_genes)
            sb = score_predictions(
                y_va[va_m],
                _row_zscore(0.30 * oof_xgb[va_m] + 0.25 * oof_lgb[va_m] + 0.225 * oof_mlp[va_m] + 0.225 * oof_mlp_pure[va_m]),
                tg_f, scored_genes,
            )
            print(
                f"  Fold {f:02d} ({time.perf_counter()-tf:5.1f}s): S2={r_s2[va_m].mean():.5f} -> "
                f"XGB={sx:.5f} | LGB={sl:.5f} | HybMLP={sm:.5f} | PureMLP={sp:.5f} | Quad={sb:.5f} ({sb - r_s2[va_m].mean():+.5f})",
                flush=True,
            )
        else:
            sb = score_predictions(
                y_va[va_m], _row_zscore(0.35 * oof_xgb[va_m] + 0.30 * oof_lgb[va_m] + 0.35 * oof_mlp[va_m]),
                tg_f, scored_genes,
            )
            print(
                f"  Fold {f:02d} ({time.perf_counter()-tf:5.1f}s): S2={r_s2[va_m].mean():.5f} -> "
                f"XGB={sx:.5f} | LGB={sl:.5f} | MLP={sm:.5f} | Tri={sb:.5f} ({sb - r_s2[va_m].mean():+.5f})",
                flush=True,
            )

    def _fit_nested_tri_blend(
        c_list: list[np.ndarray], te_c_list: list[np.ndarray] | None
    ) -> tuple[np.ndarray, np.ndarray | None, dict[str, list[float]]]:
        v_c, a_c, g_c = _precompute_row_stats(c_list, y_va, tg_va, scored_genes)
        z_1 = np.ones((len(y_va), 1), dtype=np.float64)
        oof_b = np.zeros_like(oof_s2)
        w_map: dict[str, list[float]] = {}
        te_b = None
        te_lines_arr = bundle.test_df["line"].to_numpy() if te_c_list is not None else None
        z_te_1 = np.ones((len(te_lines_arr), 1), dtype=np.float64) if te_lines_arr is not None else None
        if te_c_list is not None:
            te_b = np.zeros_like(te_c_list[0])
        for ln in SCORED_LINES:
            lm = lines_arr == ln
            for f in range(10):
                tr, va = lm & (fold_ids != f) & v_c, lm & (fold_ids == f)
                th = _fit_gated_simplex(a_c[tr], g_c[tr], z_1[tr], l2_gate=0.0)
                oof_b[va] = _apply_gated_simplex([p[va] for p in c_list], z_1[va], th)
            th_full = _fit_gated_simplex(a_c[lm & v_c], g_c[lm & v_c], z_1[lm & v_c], l2_gate=0.0)
            ex = np.exp(th_full[0] - np.max(th_full[0]))
            w_map[ln] = [round(float(x), 3) for x in ex / ex.sum()]
            if te_b is not None and te_c_list is not None and te_lines_arr is not None and z_te_1 is not None:
                te_l = te_lines_arr == ln
                te_b[te_l] = _apply_gated_simplex([p[te_l] for p in te_c_list], z_te_1[te_l], th_full)
        return _row_zscore(oof_b), (_row_zscore(te_b) if te_b is not None else None), w_map

    te_tri_h_in = [_row_zscore(te_xgb), _row_zscore(te_lgb), _row_zscore(te_mlp)] if (do_test and te_xgb is not None and te_lgb is not None and te_mlp is not None) else None
    oof_tri, te_final, tri_weights = _fit_nested_tri_blend([oof_xgb, oof_lgb, oof_mlp], te_tri_h_in)

    oof_tri_pure = te_final_pure = pure_weights = None
    if args.mlp_mode == "quad" and oof_mlp_pure is not None:
        te_tri_p_in = [_row_zscore(te_xgb), _row_zscore(te_lgb), _row_zscore(te_mlp_pure)] if (do_test and te_xgb is not None and te_lgb is not None and te_mlp_pure is not None) else None
        oof_tri_pure, te_final_pure, pure_weights = _fit_nested_tri_blend([oof_xgb, oof_lgb, oof_mlp_pure], te_tri_p_in)
        oof_final = _row_zscore(0.5 * oof_tri + 0.5 * oof_tri_pure)
        if te_final is not None and te_final_pure is not None:
            te_final = _row_zscore(0.5 * te_final + 0.5 * te_final_pure)
    else:
        oof_final = oof_tri

    mx, rx = score_predictions(y_va, oof_xgb, tg_va, scored_genes, return_per_entry=True)
    ml, rl = score_predictions(y_va, oof_lgb, tg_va, scored_genes, return_per_entry=True)
    mm, rm = score_predictions(y_va, oof_mlp, tg_va, scored_genes, return_per_entry=True)
    mt, rt = score_predictions(y_va, oof_final, tg_va, scored_genes, return_per_entry=True)
    wins_s2 = sum(1 for f in range(10) if rt[fold_ids == f].mean() > r_s2[fold_ids == f].mean())
    wins_l2 = sum(1 for f in range(10) if rt[fold_ids == f].mean() > r_l2[fold_ids == f].mean())
    pl = {ln: float(rt[lines_arr == ln].mean()) for ln in SCORED_LINES}
    pl_x = {ln: round(float(rx[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
    pl_l = {ln: round(float(rl[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
    pl_m = {ln: round(float(rm[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}

    print(f"\n=== Unified 3-Stage Strict Nested 10-Fold Summary ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  Stage 1 (L2 Rich Gate)              : {m_l2:.5f}")
    print(f"  Stage 2 (+1D u_lm Subspace)         : {m_s2:.5f} ({m_s2 - m_l2:+.5f})")
    print(f"  Stage 3A XGB (dyn beta_hat, t={args.n_trees:3d})  : {mx:.5f} | {pl_x}")
    print(f"  Stage 3B LGB (dyn beta_hat, t={args.n_trees:3d})  : {ml:.5f} | {pl_l}")
    print(f"  Stage 3C Beta-Hybrid Pearson+MSE MLP: {mm:.5f} | {pl_m}")
    if args.mlp_mode == "quad" and oof_mlp_pure is not None and oof_tri_pure is not None:
        mp, rp = score_predictions(y_va, oof_mlp_pure, tg_va, scored_genes, return_per_entry=True)
        pl_p = {ln: round(float(rp[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
        m_th = score_predictions(y_va, oof_tri, tg_va, scored_genes)
        m_tp = score_predictions(y_va, oof_tri_pure, tg_va, scored_genes)
        print(f"  Stage 3D Pure-Pearson Residual MLP  : {mp:.5f} | {pl_p}")
        print(f"  Tri-Hybrid ({m_th:.5f}) + Tri-Pure ({m_tp:.5f}) -> Quad 50/50 Blend: {mt:.5f} "
              f"(vs L2={mt - m_l2:+.5f} [{wins_l2}/10], vs S2={mt - m_s2:+.5f} [{wins_s2}/10])")
        print(f"  Per-line Quad: { {k: round(v, 4) for k, v in pl.items()} }")
        print(f"  Learned Hybrid weights: {tri_weights} | Pure weights: {pure_weights}")
    else:
        print(
            f"  Stage 3 Tri-Family Simplex Blend    : {mt:.5f} "
            f"(vs L2={mt - m_l2:+.5f} [{wins_l2}/10], vs S2={mt - m_s2:+.5f} [{wins_s2}/10])"
        )
        print(f"  Per-line Tri: { {k: round(v, 4) for k, v in pl.items()} }")
        print(f"  Learned (XGB, LGB, MLP) weights: {tri_weights}")

    if args.save_oof:
        save_kwargs = dict(
            val_idx=val_idx,
            preds=oof_final.astype(np.float32),
            preds_xgb=oof_xgb.astype(np.float32),
            preds_lgb=oof_lgb.astype(np.float32),
            preds_mlp=oof_mlp.astype(np.float32),
            fold_ids=fold_ids,
            k_scored=k_scored,
        )
        if oof_mlp_pure is not None:
            save_kwargs["preds_mlp_pure"] = oof_mlp_pure.astype(np.float32)
        np.savez_compressed(oof_dir / args.save_oof, **save_kwargs)
        print(f"Saved OOF bundle: {oof_dir / args.save_oof}")

    if do_test and args.save_sub and te_final is not None:
        out_path, report = write_test_submission(bundle, te_final, args.save_sub)
        print(f"\nSaved validated submission (NOT submitted): {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"unified_3stage_{args.mlp_mode}_{len(tags)}m",
                model_family=f"Unified3Stage_{args.mlp_mode}",
                cv_scheme="cross_line_10fold",
                cv_pearson=mt,
                script="scripts/level3_unified_curriculum.py",
                notes=f"tags={tags}; weights={tri_weights}; per_line={pl}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=mt,
                notes=f"unified_3stage_{args.mlp_mode}_{len(tags)}m; constant_rows={report['n_constant_rows']}",
            )


if __name__ == "__main__":
    main()

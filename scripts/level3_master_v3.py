"""Master 3-Stage Meta-Pipeline v3 (Diffusion-Augmented + CatBoost + Cross-Gene Transformer).

Supports both local CPU and Colab A100/L4 GPU acceleration:
  - Stage 1: Rich Context-Gated Simplex (per-line L2 softmax over base models, incl. FlowBridge)
  - Stage 2: Exact-Pearson 1D u_lm Subspace Fix (L-BFGS-B)
  - Stage 3 (5 genuinely diverse meta-learner families on DynBeta margin beta_hat_i * p_s2):
      * 3A: DynBeta XGBoost (depth-wise hist/cuda trees)
      * 3B: DynBeta LightGBM (leaf-wise trees)
      * 3C: DynBeta CatBoost (oblivious symmetric trees, native gene/line/family categoricals)
      * 3D: DynBeta Gene-Shared Residual MLPs (BetaHybrid Pearson+MSE + PurePearson)
      * 3E: CrossGeneTransformerMeta (2-layer Pre-LN Multi-Head Self-Attention across all 500
            output genes jointly, capturing co-expression modules + FlowBridge vs MoE contrasts!)
  - Stage 4: Nested 10-fold L2-regularized per-line simplex blend over all Stage-3 heads,
             plus optional Evolutionary (Differential Evolution) post-skew check and
             3,000-draw 904-gene Private-LB paired bootstrap vs SUB-049.
"""

from __future__ import annotations

import argparse
import gc
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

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
from scripts.level3_unified_curriculum import (
    DirectPearsonGeneRefiner,
    _build_mlp_static_tensor,
    _build_rho_features,
    _compute_aligned_disagreement,
    _concat_src_for_mlp,
    _make_aligned_long_df,
    _pearson_loss_torch,
)

# Best 13-model pool: 12 proven models (with Step 26b fulltest fix) + Step 22 FlowBridge (+0.00061 S2!)
DEFAULT_TAGS_13_FLOW: list[str] = [
    "step2_cross_line_ridge_source_only",
    "step8_sixline_bayesian_gp_source_only",
    "step10_sharp_pairwise_gp_source_only",
    "step15_subspace_bayesian_gp_source_only",
    "step17_gpu_bioaug_crossline_attn_source_only",
    "step18_gpu_bioaug_raw6546_source_only",
    "step19_gpu_swa_grok_attn_source_only",
    "step20_gpu_swa_grok_raw6546_source_only",
    "step21_gpu_unified_moe_source_only",
    "step22_gpu_flow_bridge_source_only",
    "step23_gpu_attn_raw6546_source_only",
    "step26b_gpu_unified_moe4_fulltest_source_only",
    "step30_cpu_multiview_gp_source_only",
]


class CrossGeneTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN across all 500 scored genes."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.20) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, d)
        x = x + self.drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class CrossGeneTransformerMetaRefiner(nn.Module):
    """Joint 500-gene Self-Attention Stage-3 Meta-Refiner with DynBeta residual anchor."""

    def __init__(
        self,
        f_dim: int,
        n_genes: int = 500,
        n_lines: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.g_emb = nn.Embedding(n_genes, 16)
        self.l_emb = nn.Embedding(n_lines, 8)
        self.in_proj = nn.Sequential(
            nn.Linear(f_dim + 16 + 8, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [CrossGeneTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, x: torch.Tensor, p0: torch.Tensor, beta: torch.Tensor, line_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, g_n, _ = x.shape
        g_ids = torch.arange(g_n, device=x.device).unsqueeze(0).expand(bsz, g_n)
        ge = self.g_emb(g_ids)
        le = self.l_emb(line_id).unsqueeze(1).expand(bsz, g_n, -1)
        h = self.in_proj(torch.cat([x, ge, le], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        delta = self.head(self.norm_out(h)).squeeze(-1)
        return p0 * beta[:, None] + delta, delta


def _paired_gene_bootstrap(
    r_new: np.ndarray,
    r_ref: np.ndarray,
    genes_arr: np.ndarray,
    n_boot: int = 3000,
    n_genes_draw: int = 904,
    seed: int = 42,
) -> tuple[float, float, float]:
    g_to_rows: dict[str, list[int]] = {}
    for i, g in enumerate(genes_arr):
        g_to_rows.setdefault(str(g), []).append(i)
    g_list = list(g_to_rows.keys())
    g_cnt = np.array([len(g_to_rows[g]) for g in g_list], dtype=np.float64)
    g_sum_new = np.array([r_new[g_to_rows[g]].sum() for g in g_list], dtype=np.float64)
    g_sum_ref = np.array([r_ref[g_to_rows[g]].sum() for g in g_list], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g_list), size=(n_boot, n_genes_draw))
    cnt = g_cnt[idx].sum(axis=1)
    diffs = (g_sum_new[idx].sum(axis=1) - g_sum_ref[idx].sum(axis=1)) / cnt
    return float(diffs.mean()), float(diffs.std()), float((diffs > 0).mean())


def compute_col_impact_stats(
    pool_lines: np.ndarray,
    y500_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-strict per-scored-line output-column RMS & positive fraction (4, 500).
    Resolves Cédric's EDA §6 Simpson's paradox (baseline has rho=0.069 with impact within scored genes).
    """
    col_rms = np.zeros((4, y500_pool.shape[1]), dtype=np.float32)
    col_fpos = np.zeros((4, y500_pool.shape[1]), dtype=np.float32)
    for li, ln in enumerate(SCORED_LINES):
        m = pool_lines == ln
        sub = y500_pool[m]
        valid = ~np.isnan(sub)
        cnt = np.maximum(valid.sum(axis=0), 1)
        s_clean = np.where(valid, sub, 0.0)
        col_rms[li] = np.sqrt((s_clean * s_clean).sum(axis=0) / cnt).astype(np.float32)
        col_fpos[li] = ((s_clean > 0.0) & valid).sum(axis=0).astype(np.float32) / cnt
    return col_rms, col_fpos


def compute_eda_source_features(
    query_lines: np.ndarray,
    query_genes: np.ndarray,
    pool_meta: pd.DataFrame,
    y500_pool: np.ndarray,
    g2c: dict[str, int],
) -> np.ndarray:
    """Compute 5 leak-free, test-available source-regime features from Cédric's EDA:
    [pairwise_src_agree_mean, pairwise_src_agree_min, src_row_mean, src_frac_pos, target_in_genes].
    """
    y_clean = np.nan_to_num(y500_pool.astype(np.float64, copy=False), nan=0.0)
    by_g: dict[str, list[tuple[str, int]]] = {}
    p_lines = pool_meta["line"].astype(str).to_numpy()
    p_genes = pool_meta["target_gene"].astype(str).to_numpy()
    for ri in range(len(p_genes)):
        by_g.setdefault(p_genes[ri], []).append((p_lines[ri], ri))
    out = np.zeros((len(query_genes), 5), dtype=np.float64)
    for i, (tl, g) in enumerate(zip(query_lines, query_genes)):
        tl_s, g_s = str(tl), str(g)
        out[i, 4] = 1.0 if g_s in g2c else 0.0
        srcs = [ri for sl, ri in by_g.get(g_s, []) if sl != tl_s]
        if not srcs:
            continue
        mat = y_clean[srcs]
        out[i, 2] = float(np.mean(mat))
        out[i, 3] = float(np.mean(mat > 0.0))
        if len(srcs) >= 2:
            mc = mat - mat.mean(axis=1, keepdims=True)
            mu = mc / np.maximum(np.linalg.norm(mc, axis=1, keepdims=True), 1e-12)
            cm = mu @ mu.T
            vals = cm[np.triu_indices(len(srcs), k=1)]
            out[i, 0] = float(vals.mean())
            out[i, 1] = float(vals.min())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Master 3-Stage Meta-Pipeline v3.")
    parser.add_argument("--tags", nargs="+", default=DEFAULT_TAGS_13_FLOW)
    parser.add_argument("--l2-gate", type=float, default=0.30)
    parser.add_argument("--l2-ulm", type=float, default=0.002)
    parser.add_argument("--l2-blend", type=float, default=0.02)
    parser.add_argument("--kl-blend", type=float, default=5e-4, help="KL-to-uniform shrinkage tau for Stage-4 simplex (fixes dead-no-op l2_blend).")
    parser.add_argument("--n-trees", type=int, default=200)
    parser.add_argument("--cb-iters", type=int, default=550)
    parser.add_argument("--cb-depth", type=int, default=5)
    parser.add_argument("--mlp-seeds", type=int, default=2)
    parser.add_argument("--mlp-epochs", type=int, default=20)
    parser.add_argument("--xform-seeds", type=int, default=3)
    parser.add_argument("--xform-epochs", type=int, default=24)
    parser.add_argument("--xform-dim", type=int, default=64)
    parser.add_argument("--xform-layers", type=int, default=2)
    parser.add_argument("--group-kfold", action="store_true", help="Run strict 0%-gene-overlap GroupKFold.")
    parser.add_argument("--dual-deg", action="store_true", help="Add DEG-weighted (1 + deg_alpha*|y_z|) XGB/LGB/CAT heads.")
    parser.add_argument("--deg-alpha", type=float, default=0.50)
    parser.add_argument("--use-complex-eb", action="store_true", help="Feed leak-free Step 36 Protein-Complex & Twin EB features into all Stage-3 heads.")
    parser.add_argument("--use-eda-feats", action="store_true", help="Feed 5 leak-free source-agreement/sign/missingness EDA features into Stages 1-3.")
    parser.add_argument("--gpu-trees", action="store_true", help="Run XGBoost and CatBoost on CUDA GPU when available (~5x speedup).")
    parser.add_argument("--skip-catboost", action="store_true")
    parser.add_argument("--skip-xform", action="store_true")
    parser.add_argument("--pure-xform", action="store_true", help="Add Stage-3F Noise-Robust Pure-Pearson Cross-Gene Transformer (SWA + u_lm orthogonality lock + jitter).")
    parser.add_argument("--only-pxform", action="store_true", help="Fast path: skip GBDTs/MLPs/HybXForm and train ONLY PureXForm (for XL scaling).")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--save-sub", type=str, default=None)
    parser.add_argument("--save-oof", type=str, default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if not use_cuda:
        torch.set_num_threads(6)

    bundle = load_data_bundle()
    oof_dir = get_project_root() / "experiments" / "oof"
    sub_dir = get_submissions_dir()
    tags = list(args.tags)
    print(
        f"=== Master 3-Stage Meta-Pipeline v3 ({len(tags)} models | device={device} | "
        f"split={'GroupKFold_0pct' if args.group_kfold else 'cross_line_10fold'}) ===",
        flush=True,
    )

    base_list: list[np.ndarray] = []
    val_idx = fold_ids = k_scored = None
    for tag in tags:
        d = np.load(oof_dir / f"{tag}_cross_line_10fold.npz")
        if val_idx is None:
            val_idx, fold_ids, k_scored = d["val_idx"], d["fold_ids"], d["k_scored"]
            preds_arr = d["preds"].astype(np.float64)
        elif np.array_equal(val_idx, d["val_idx"]):
            preds_arr = d["preds"].astype(np.float64)
        else:
            idx_map = {int(v): i for i, v in enumerate(d["val_idx"])}
            preds_arr = d["preds"][[idx_map[int(v)] for v in val_idx]].astype(np.float64)
        base_list.append(_row_zscore(preds_arr))

    assert val_idx is not None and fold_ids is not None and k_scored is not None
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    gene_cols = list(bundle.context.gene_cols)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    sc_l2i = {ln: i for i, ln in enumerate(SCORED_LINES)}
    lines_idx = np.array([sc_l2i[str(ln)] for ln in lines_arr], dtype=np.int64)

    if args.group_kfold:
        gkf_folds = np.zeros(len(val_idx), dtype=np.int64)
        for fi, (_, va_g) in enumerate(GroupKFold(n_splits=10).split(y_va, groups=tg_va)):
            gkf_folds[va_g] = fi
        fold_ids = gkf_folds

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

    eda_va = np.zeros((n_va, 5), dtype=np.float64)
    eda_mu = np.zeros((1, 5), dtype=np.float64)
    eda_sd = np.ones((1, 5), dtype=np.float64)
    if args.use_eda_feats:
        for f in range(10):
            va_m = fold_ids == f
            pool_m = full_folds != f
            eda_va[va_m] = compute_eda_source_features(
                lines_arr[va_m], meta_va["target_gene"].to_numpy()[va_m],
                bundle.meta.loc[pool_m], y500_all[pool_m], g2c,
            )
        eda_mu = eda_va.mean(axis=0, keepdims=True)
        eda_sd = np.maximum(eda_va.std(axis=0, keepdims=True), 1e-6)
        eda_va_z = (eda_va - eda_mu) / eda_sd
    else:
        eda_va_z = np.zeros((n_va, 0), dtype=np.float64)

    # === STAGE 1: Rich Context-Gated Simplex ===
    z_orig_va = _build_gate_features(k_scored, [None] * len(base_list), base_list, b_expr_z)
    z_rich_va = np.hstack([z_orig_va, src_has_va, mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va, eda_va_z])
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

    # Row-standardized masked targets
    sg_to_pos = {g: i for i, g in enumerate(scored_genes)}
    y_mask = ~np.isnan(y_va)
    for i, g in enumerate(tg_va):
        if g in sg_to_pos:
            y_mask[i, sg_to_pos[g]] = False
    y_tz_zero = np.zeros_like(y_va)
    for i in range(n_va):
        m = y_mask[i]
        v = y_va[i, m]
        vc = v - float(v.mean())
        sd = float(np.sqrt(np.mean(vc * vc)))
        if sd > 1e-8:
            y_tz_zero[i, m] = vc / sd

    # === STAGE 2: Exact-Pearson 1D u_lm Subspace Corrector ===
    u_mat_va = np.vstack([u_lm_500[str(ln)] for ln in lines_arr])
    c_l2_va = np.sum(oof_l2 * u_mat_va, axis=1, keepdims=True)
    c_std_m_va = np.std(np.stack([np.sum(p * u_mat_va, axis=1) for p in base_list], axis=0), axis=0, keepdims=True).T
    x_ulm_va = np.hstack([
        c_l2_va, np.abs(c_l2_va), c_std_m_va, src_has_va,
        mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va,
        (k_scored == 1).astype(np.float64)[:, None],
        (k_scored == 3).astype(np.float64)[:, None],
        b_expr_z[:, None],
        eda_va_z,
    ])
    oof_s2 = np.zeros_like(oof_l2)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f), lm & (fold_ids == f)
            oof_s2[va], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr], y_tz_zero[tr], y_mask[tr], x_ulm_va[tr],
                oof_l2[va], x_ulm_va[va], u_lm_500[ln], l2_u=args.l2_ulm,
            )
    m_s2, r_s2 = score_predictions(y_va, oof_s2, tg_va, scored_genes, return_per_entry=True)
    print(f"Stage 2 (+1D u_lm):     {m_s2:.5f} (delta={m_s2 - m_l2:+.5f})", flush=True)

    # Distribution-aligned disagreement & rho features (OOF <-> Test parity)
    dis_va = _compute_aligned_disagreement(base_list, tags, lines_arr)
    c_s2_va = np.sum(oof_s2 * u_mat_va, axis=1, keepdims=True)
    c_std_m_va_z = np.zeros(n_va, dtype=np.float64)
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        lv = np.log(np.maximum(c_std_m_va.ravel()[lm], 1e-5))
        c_std_m_va_z[lm] = (lv - float(lv.mean())) / max(float(lv.std()), 1e-6)
    x_rho_va = _build_rho_features(
        dis_va, c_s2_va, c_std_m_va_z, k_scored, src_has_va,
        mean_lnc_va, min_lnc_va, mean_rms_va, kd_base, kd_base_diff,
    )
    if args.use_eda_feats:
        x_rho_va = np.hstack([x_rho_va, eda_va])

    mlp_static_va = _build_mlp_static_tensor(
        oof_s2, oof_l2, base_list, dis_va, lines_idx, k_scored, kd_base, kd_base_diff,
        mean_lnc_va, min_lnc_va, mean_c_va, mean_rms_va,
        base_tgt_500, base_diff_500, lm_resp_500, same_fam_va,
    )

    # Test setup
    do_test = (not args.skip_test) and (not args.group_kfold) and (args.save_sub is not None)
    te_list = te_l2 = te_s2 = te_lines_idx = dis_te = x_rho_te = src_6_te = x_mlp_te_np = None
    k_te = kd_base_te = kd_base_diff_te = mean_lnc_te = min_lnc_te = mean_c_te = mean_rms_te = None
    te_pref_id = same_fam_te = eda_te = None
    if do_test:
        te_list = [
            _row_zscore(pd.read_csv(sub_dir / TAG_TO_SUBFILE[t])[scored_genes].to_numpy(dtype=np.float64))
            for t in tags
        ]
        te_lines = bundle.test_df["line"].to_numpy()
        te_genes = bundle.test_df["target_gene"].to_numpy()
        te_lines_idx = np.array([sc_l2i[str(ln)] for ln in te_lines], dtype=np.int64)
        sc_meta = bundle.meta.loc[~bundle.meta["extra_line"]]
        sc_cnt = sc_meta.groupby("target_gene")["line"].nunique().to_dict()
        k_te = np.array([int(sc_cnt.get(g, 0)) for g in te_genes], dtype=np.int64)
        b6_te = np.array([[b_log[s_ln][g2c[g]] if g in g2c else 0.0 for s_ln in ALL_LINES] for g in te_genes], dtype=np.float64)
        kd_base_te = np.array([b_log[str(ln)][g2c[g]] if g in g2c else 0.0 for ln, g in zip(te_lines, te_genes)], dtype=np.float64)
        kd_base_diff_te = kd_base_te - b6_te.mean(axis=1)
        b_expr_te_z = (kd_base_te - kd_base.mean()) / max(float(kd_base.std()), 1e-6)
        sh_te, sl_te, sc_te, sr_te = compute_source_bio_features(te_lines, te_genes, bundle.meta, y500_all, u_lm_500)
        mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te = _summarize_src_bio(sh_te, sl_te, sc_te, sr_te)
        if args.use_eda_feats:
            eda_te = compute_eda_source_features(te_lines, te_genes, bundle.meta, y500_all, g2c)
            eda_te_z = (eda_te - eda_mu) / eda_sd
        else:
            eda_te_z = np.zeros((len(te_lines), 0), dtype=np.float64)
        z_rich_te = np.hstack([
            _build_gate_features(k_te, [None] * len(te_list), te_list, b_expr_te_z),
            sh_te, mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te, eda_te_z,
        ])
        te_l2 = np.zeros_like(te_list[0])
        for ln in SCORED_LINES:
            tr_l, te_l = (lines_arr == ln) & valid_all, te_lines == ln
            th = _fit_gated_simplex(a_all[tr_l], g_all[tr_l], z_rich_va[tr_l], l2_gate=args.l2_gate)
            te_l2[te_l] = _apply_gated_simplex([p[te_l] for p in te_list], z_rich_te[te_l], th)
        te_l2 = _row_zscore(te_l2)

        u_mat_te = np.vstack([u_lm_500[str(ln)] for ln in te_lines])
        c_l2_te = np.sum(te_l2 * u_mat_te, axis=1, keepdims=True)
        c_std_m_te = np.std(np.stack([np.sum(p * u_mat_te, axis=1) for p in te_list], axis=0), axis=0, keepdims=True).T
        x_ulm_te = np.hstack([
            c_l2_te, np.abs(c_l2_te), c_std_m_te, sh_te,
            mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te,
            (k_te == 1).astype(np.float64)[:, None],
            (k_te == 3).astype(np.float64)[:, None],
            b_expr_te_z[:, None],
            eda_te_z,
        ])
        te_s2 = np.zeros_like(te_l2)
        for ln in SCORED_LINES:
            tr_l, te_l = lines_arr == ln, te_lines == ln
            te_s2[te_l], _ = fit_apply_1d_ulm_pearson(
                oof_l2[tr_l], y_tz_zero[tr_l], y_mask[tr_l], x_ulm_va[tr_l],
                te_l2[te_l], x_ulm_te[te_l], u_lm_500[ln], l2_u=args.l2_ulm,
            )
        dis_te = _compute_aligned_disagreement(te_list, tags, te_lines)
        c_s2_te = np.sum(te_s2 * u_mat_te, axis=1, keepdims=True)
        c_std_m_te_z = np.zeros(len(te_lines), dtype=np.float64)
        for ln in SCORED_LINES:
            lm_t = te_lines == ln
            lv_te = np.log(np.maximum(c_std_m_te.ravel()[lm_t], 1e-5))
            c_std_m_te_z[lm_t] = (lv_te - float(lv_te.mean())) / max(float(lv_te.std()), 1e-6)
        x_rho_te = _build_rho_features(
            dis_te, c_s2_te, c_std_m_te_z, k_te, sh_te,
            mean_lnc_te, min_lnc_te, mean_rms_te, kd_base_te, kd_base_diff_te,
        )
        if args.use_eda_feats and eda_te is not None:
            x_rho_te = np.hstack([x_rho_te, eda_te])
        te_prefs = [_extract_prefix(g_sym_map.get(str(g), "")) for g in te_genes]
        te_pref_id = np.array([p2id.get(p, 0) for p in te_prefs], dtype=np.int32)
        same_fam_te = np.array([[(tp != "" and tp == op) for op in out_prefs] for tp in te_prefs], dtype=bool)
        src_6_te = build_source_500(te_lines, te_genes, bundle.meta, y500_all)
        mlp_static_te = _build_mlp_static_tensor(
            te_s2, te_l2, te_list, dis_te, te_lines_idx, k_te, kd_base_te, kd_base_diff_te,
            mean_lnc_te, min_lnc_te, mean_c_te, mean_rms_te,
            base_tgt_500, base_diff_500, lm_resp_500, same_fam_te,
        )
        x_mlp_te_np = _concat_src_for_mlp(mlp_static_te, src_6_te)
        del mlp_static_te
        gc.collect()

    # Optional Step 36 leak-free Protein-Complex & Functional Twin EB features (strictly from Stage-2 OOF!)
    c_eb_oof = t_eb_oof = c_eb_norm_oof = None
    c_eb_te = t_eb_te = c_eb_norm_te = None
    if args.use_complex_eb:
        from scripts.protein_complex_eb_post import _compute_eb_terms_for_queries, extract_symbol_keys

        meta_all_r = bundle.meta.reset_index(drop=True)
        tg_all_s = meta_all_r["target_gene"].astype(str).to_numpy()
        sym_all_s = meta_all_r["target_symbol"].astype(str).to_numpy()
        ln_all_s = meta_all_r["line"].astype(str).to_numpy()
        nc_all_f = meta_all_r["n_cells"].to_numpy(dtype=np.float64)
        w_all_f = nc_all_f / (nc_all_f + 30.0)
        y_all500_f = bundle.x_all[:, sc_idx].astype(np.float64)
        sg2p_eb = {g: ii for ii, g in enumerate(scored_genes)}
        ym_all_f = ~np.isnan(y_all500_f)
        for ii, gg in enumerate(tg_all_s):
            if gg in sg2p_eb:
                ym_all_f[ii, sg2p_eb[gg]] = False
        yz_all_f = np.zeros_like(y_all500_f)
        for ii in range(len(y_all500_f)):
            mm = ym_all_f[ii]
            if mm.sum() >= 2:
                vv = y_all500_f[ii, mm]
                vvc = vv - float(vv.mean())
                ssd = float(np.sqrt(np.mean(vvc * vvc)))
                if ssd > 1e-8:
                    yz_all_f[ii, mm] = vvc / ssd
        lm_df_eb = bundle.context.line_mean_df.set_index("line")[gene_cols]
        u6546_eb, u500_eb = {}, {}
        for ln_e in ALL_LINES:
            vv = np.nan_to_num(lm_df_eb.loc[ln_e].to_numpy(dtype=np.float64), nan=0.0)
            vvc = vv - float(vv.mean())
            u6546_eb[ln_e] = vvc / max(float(np.linalg.norm(vvc)), 1e-8)
            v5 = vv[sc_idx]
            v5c = v5 - float(v5.mean())
            u500_eb[ln_e] = v5c / max(float(np.linalg.norm(v5c)), 1e-8)
        x_orth_eb = np.nan_to_num(bundle.x_all.astype(np.float64), nan=0.0)
        for ln_e in ALL_LINES:
            mm = ln_all_s == ln_e
            sub = x_orth_eb[mm]
            sub = sub - sub.mean(axis=1, keepdims=True)
            uu = u6546_eb[ln_e]
            sub = sub - (sub @ uu)[:, None] * uu[None, :]
            x_orth_eb[mm] = sub / np.maximum(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8)
        x_orth_eb = x_orth_eb.astype(np.float32)
        yz_orth_eb = np.zeros_like(yz_all_f, dtype=np.float32)
        for ln_e in SCORED_LINES:
            mm = ln_all_s == ln_e
            uu = u500_eb[ln_e]
            ss = yz_all_f[mm] - (yz_all_f[mm] @ uu)[:, None] * uu[None, :]
            yz_orth_eb[mm] = (ss / np.maximum(np.linalg.norm(ss, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        tr_k_eb = [extract_symbol_keys(s) for s in sym_all_s]
        tr_kf_eb = np.array([k[0] for k in tr_k_eb])
        tr_kr_eb = np.array([k[1] for k in tr_k_eb])
        tr_kc_eb = np.array([k[2] for k in tr_k_eb])

        c_eb_oof, t_eb_oof = _compute_eb_terms_for_queries(
            lines_arr.astype(str), meta_va["target_gene"].astype(str).to_numpy(),
            meta_va["target_symbol"].astype(str).to_numpy(), oof_s2, fold_ids,
            ln_all_s, tg_all_s, tr_kf_eb, tr_kr_eb, tr_kc_eb, w_all_f, yz_all_f, yz_orth_eb, x_orth_eb,
            full_folds, u500_eb,
        )
        c_eb_norm_oof = np.linalg.norm(c_eb_oof, axis=1) / np.sqrt(500.0)
        print(f"Step 36 Complex-EB features ready (non-zero OOF rows: {(c_eb_norm_oof > 1e-4).sum()}/{len(c_eb_norm_oof)})", flush=True)
        if do_test and te_s2 is not None and x_mlp_te_np is not None:
            c_eb_te, t_eb_te = _compute_eb_terms_for_queries(
                bundle.test_df["line"].astype(str).to_numpy(),
                bundle.test_df["target_gene"].astype(str).to_numpy(),
                bundle.test_df["target_symbol"].astype(str).to_numpy(), te_s2, None,
                ln_all_s, tg_all_s, tr_kf_eb, tr_kr_eb, tr_kc_eb, w_all_f, yz_all_f, yz_orth_eb, x_orth_eb,
                None, u500_eb,
            )
            c_eb_norm_te = np.linalg.norm(c_eb_te, axis=1) / np.sqrt(500.0)
            eb_te_stack = np.stack([
                c_eb_te.astype(np.float32),
                np.broadcast_to(c_eb_norm_te.astype(np.float32)[:, None], c_eb_te.shape),
                (c_eb_te - te_s2).astype(np.float32),
                t_eb_te.astype(np.float32),
            ], axis=-1)
            x_mlp_te_np = np.concatenate([x_mlp_te_np, eb_te_stack], axis=-1)
        if args.use_eda_feats and do_test and x_mlp_te_np is not None and eda_te is not None:
            eda_te_3d = np.broadcast_to(eda_te.astype(np.float32)[:, None, :], (len(eda_te), 500, 5))
            crms_full, cfpos_full = compute_col_impact_stats(bundle.meta["line"].astype(str).to_numpy(), y500_all)
            col_te_3d = np.stack([crms_full[te_lines_idx], cfpos_full[te_lines_idx]], axis=-1)
            x_mlp_te_np = np.concatenate([x_mlp_te_np, eda_te_3d, col_te_3d], axis=-1)
        del x_orth_eb, yz_orth_eb, yz_all_f
        gc.collect()
    elif args.use_eda_feats and do_test and x_mlp_te_np is not None and eda_te is not None:
        eda_te_3d = np.broadcast_to(eda_te.astype(np.float32)[:, None, :], (len(eda_te), 500, 5))
        crms_full, cfpos_full = compute_col_impact_stats(bundle.meta["line"].astype(str).to_numpy(), y500_all)
        col_te_3d = np.stack([crms_full[te_lines_idx], cfpos_full[te_lines_idx]], axis=-1)
        x_mlp_te_np = np.concatenate([x_mlp_te_np, eda_te_3d, col_te_3d], axis=-1)

    # === STAGE 3: Multi-Family Meta-Ensemble (with optional Exp A4 DEG-weighted dual GBDTs) ===
    oof_xgb = np.zeros_like(oof_s2)
    oof_lgb = np.zeros_like(oof_s2)
    oof_cat = np.zeros_like(oof_s2) if not args.skip_catboost else None
    oof_xgb_deg = np.zeros_like(oof_s2) if args.dual_deg else None
    oof_lgb_deg = np.zeros_like(oof_s2) if args.dual_deg else None
    oof_cat_deg = np.zeros_like(oof_s2) if (args.dual_deg and not args.skip_catboost) else None
    oof_mlp_h = np.zeros_like(oof_s2)
    oof_mlp_p = np.zeros_like(oof_s2)
    oof_xform = np.zeros_like(oof_s2) if not args.skip_xform else None
    oof_pxform = np.zeros_like(oof_s2) if args.pure_xform else None

    te_xgb = np.zeros_like(te_s2) if do_test else None
    te_lgb = np.zeros_like(te_s2) if do_test else None
    te_cat = np.zeros_like(te_s2) if (do_test and not args.skip_catboost) else None
    te_xgb_deg = np.zeros_like(te_s2) if (do_test and args.dual_deg) else None
    te_lgb_deg = np.zeros_like(te_s2) if (do_test and args.dual_deg) else None
    te_cat_deg = np.zeros_like(te_s2) if (do_test and args.dual_deg and not args.skip_catboost) else None
    te_mlp_h = np.zeros_like(te_s2) if do_test else None
    te_mlp_p = np.zeros_like(te_s2) if do_test else None
    te_xform = np.zeros_like(te_s2) if (do_test and not args.skip_xform) else None
    te_pxform = np.zeros_like(te_s2) if (do_test and args.pure_xform) else None

    xgb_params = {
        "tree_method": "hist",
        "device": "cuda" if (args.gpu_trees and use_cuda) else "cpu",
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
        "nthread": 8,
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
        "n_jobs": 8,
        "verbose": -1,
        "seed": 42,
    }

    y_tz_zero_f32 = y_tz_zero.astype(np.float32)
    y_mask_f32 = y_mask.astype(np.float32)

    for f in range(10):
        tf = time.perf_counter()
        tr_m = fold_ids != f
        va_m = fold_ids == f
        pool_m = full_folds != f
        tr_idx_l = np.where(tr_m)[0]
        va_idx_l = np.where(va_m)[0]

        # Inner-OOF dynamic beta_hat_i = E[rho_i | x_i]
        beta_tr_row = np.zeros(len(tr_idx_l), dtype=np.float64)
        beta_va_row = np.zeros(len(va_idx_l), dtype=np.float64)
        beta_te_row = np.zeros(len(bundle.test_df), dtype=np.float64) if do_test else None
        for ln in SCORED_LINES:
            tr_l = tr_m & (lines_arr == ln)
            va_l = va_m & (lines_arr == ln)
            tr_pos = np.where(lines_arr[tr_m] == ln)[0]
            va_pos = np.where(lines_arr[va_m] == ln)[0]
            mu_r = x_rho_va[tr_l].mean(axis=0, keepdims=True)
            sd_r = np.maximum(x_rho_va[tr_l].std(axis=0, keepdims=True), 1e-6)
            xtr_s = (x_rho_va[tr_l] - mu_r) / sd_r
            xva_s = (x_rho_va[va_l] - mu_r) / sd_r
            y_r = r_s2[tr_l]
            f_tr = fold_ids[tr_l]
            inner_pred = np.zeros(len(y_r), dtype=np.float64)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for inf in np.unique(f_tr):
                    itr, iva = f_tr != inf, f_tr == inf
                    rg = Ridge(alpha=50.0).fit(xtr_s[itr], y_r[itr])
                    hb = HistGradientBoostingRegressor(
                        max_depth=3, max_iter=60, learning_rate=0.05,
                        min_samples_leaf=30, l2_regularization=20.0, random_state=42,
                    ).fit(xtr_s[itr], y_r[itr])
                    inner_pred[iva] = 0.55 * rg.predict(xtr_s[iva]) + 0.45 * hb.predict(xtr_s[iva])
                rg_f = Ridge(alpha=50.0).fit(xtr_s, y_r)
                hb_f = HistGradientBoostingRegressor(
                    max_depth=3, max_iter=60, learning_rate=0.05,
                    min_samples_leaf=30, l2_regularization=20.0, random_state=42,
                ).fit(xtr_s, y_r)
                beta_tr_row[tr_pos] = np.clip(inner_pred, 0.25, 0.92)
                beta_va_row[va_pos] = np.clip(0.55 * rg_f.predict(xva_s) + 0.45 * hb_f.predict(xva_s), 0.25, 0.92)
                if do_test and x_rho_te is not None and beta_te_row is not None:
                    te_l = bundle.test_df["line"].to_numpy() == ln
                    xte_s = (x_rho_te[te_l] - mu_r) / sd_r
                    beta_te_row[te_l] = np.clip(0.55 * rg_f.predict(xte_s) + 0.45 * hb_f.predict(xte_s), 0.25, 0.92)

        src_6_f = build_source_500(lines_arr, meta_va["target_gene"].to_numpy(), bundle.meta.loc[pool_m], y500_all[pool_m])
        dis_tr = {k: v[tr_m] for k, v in dis_va.items()}
        dis_va_f = {k: v[va_m] for k, v in dis_va.items()}

        x_tr_df, bm_tr = _make_aligned_long_df(
            oof_s2[tr_m], oof_l2[tr_m], [p[tr_m] for p in base_list], tags, dis_tr, beta_tr_row,
            src_6_f[tr_m], lines_idx[tr_m], k_scored[tr_m], kd_base[tr_m], kd_base_diff[tr_m],
            mean_lnc_va[tr_m], min_lnc_va[tr_m], mean_c_va[tr_m], mean_rms_va[tr_m],
            base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[tr_m], same_fam_va[tr_m], n_pref_cats,
        )
        x_va_df, bm_va = _make_aligned_long_df(
            oof_s2[va_m], oof_l2[va_m], [p[va_m] for p in base_list], tags, dis_va_f, beta_va_row,
            src_6_f[va_m], lines_idx[va_m], k_scored[va_m], kd_base[va_m], kd_base_diff[va_m],
            mean_lnc_va[va_m], min_lnc_va[va_m], mean_c_va[va_m], mean_rms_va[va_m],
            base_tgt_500, base_diff_500, lm_resp_500, va_pref_id[va_m], same_fam_va[va_m], n_pref_cats,
        )
        bm_tr_s = (np.repeat(beta_tr_row, 500) * bm_tr).astype(np.float32)
        bm_va_s = (np.repeat(beta_va_row, 500) * bm_va).astype(np.float32)
        if args.use_complex_eb and c_eb_oof is not None and t_eb_oof is not None and c_eb_norm_oof is not None:
            x_tr_df["complex_eb"] = c_eb_oof[tr_m].ravel().astype(np.float32)
            x_tr_df["complex_eb_norm"] = np.repeat(c_eb_norm_oof[tr_m], 500).astype(np.float32)
            x_tr_df["complex_eb_diff"] = (c_eb_oof[tr_m] - oof_s2[tr_m]).ravel().astype(np.float32)
            x_tr_df["twin_eb"] = t_eb_oof[tr_m].ravel().astype(np.float32)
            x_va_df["complex_eb"] = c_eb_oof[va_m].ravel().astype(np.float32)
            x_va_df["complex_eb_norm"] = np.repeat(c_eb_norm_oof[va_m], 500).astype(np.float32)
            x_va_df["complex_eb_diff"] = (c_eb_oof[va_m] - oof_s2[va_m]).ravel().astype(np.float32)
            x_va_df["twin_eb"] = t_eb_oof[va_m].ravel().astype(np.float32)
        crms_f = cfpos_f = None
        if args.use_eda_feats:
            crms_f, cfpos_f = compute_col_impact_stats(
                bundle.meta.loc[pool_m, "line"].astype(str).to_numpy(), y500_all[pool_m]
            )
            for ei, ename in enumerate(("eda_agree_mean", "eda_agree_min", "eda_src_mean", "eda_src_fpos", "eda_in_genes")):
                x_tr_df[ename] = np.repeat(eda_va[tr_m, ei], 500).astype(np.float32)
                x_va_df[ename] = np.repeat(eda_va[va_m, ei], 500).astype(np.float32)
            x_tr_df["col_rms_fold"] = crms_f[lines_idx[tr_m]].ravel()
            x_tr_df["col_fpos_fold"] = cfpos_f[lines_idx[tr_m]].ravel()
            x_va_df["col_rms_fold"] = crms_f[lines_idx[va_m]].ravel()
            x_va_df["col_fpos_fold"] = cfpos_f[lines_idx[va_m]].ravel()
        y_tr_1d = y_tz_zero[tr_m].ravel().astype(np.float32)
        valid_tr = y_mask[tr_m].ravel()

        x_te_df = bm_te_s = None
        if do_test and te_s2 is not None and te_l2 is not None and te_list is not None and dis_te is not None and beta_te_row is not None and src_6_te is not None and te_lines_idx is not None and k_te is not None and kd_base_te is not None and kd_base_diff_te is not None and mean_lnc_te is not None and min_lnc_te is not None and mean_c_te is not None and mean_rms_te is not None and te_pref_id is not None and same_fam_te is not None:
            x_te_df, bm_te = _make_aligned_long_df(
                te_s2, te_l2, te_list, tags, dis_te, beta_te_row, src_6_te, te_lines_idx,
                k_te, kd_base_te, kd_base_diff_te, mean_lnc_te, min_lnc_te, mean_c_te,
                mean_rms_te, base_tgt_500, base_diff_500, lm_resp_500, te_pref_id,
                same_fam_te, n_pref_cats,
            )
            bm_te_s = (np.repeat(beta_te_row, 500) * bm_te).astype(np.float32)
            if args.use_complex_eb and c_eb_te is not None and t_eb_te is not None and c_eb_norm_te is not None:
                x_te_df["complex_eb"] = c_eb_te.ravel().astype(np.float32)
                x_te_df["complex_eb_norm"] = np.repeat(c_eb_norm_te, 500).astype(np.float32)
                x_te_df["complex_eb_diff"] = (c_eb_te - te_s2).ravel().astype(np.float32)
                x_te_df["twin_eb"] = t_eb_te.ravel().astype(np.float32)
            if args.use_eda_feats and eda_te is not None and crms_f is not None and cfpos_f is not None:
                for ei, ename in enumerate(("eda_agree_mean", "eda_agree_min", "eda_src_mean", "eda_src_fpos", "eda_in_genes")):
                    x_te_df[ename] = np.repeat(eda_te[:, ei], 500).astype(np.float32)
                x_te_df["col_rms_fold"] = crms_f[te_lines_idx].ravel()
                x_te_df["col_fpos_fold"] = cfpos_f[te_lines_idx].ravel()

        # Precompute Exp A4 DEG-magnitude sample weights (normalized to mean 1.0)
        w_deg_tr = None
        if args.dual_deg:
            wd = 1.0 + args.deg_alpha * np.abs(y_tr_1d[valid_tr])
            w_deg_tr = (wd / float(wd.mean())).astype(np.float32)

        # 3A: XGBoost (Uniform + optional DEG-weighted)
        if not args.only_pxform:
            dtr = xgb.DMatrix(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr], enable_categorical=True)
            dva = xgb.DMatrix(x_va_df, base_margin=bm_va_s, enable_categorical=True)
            dte = xgb.DMatrix(x_te_df, base_margin=bm_te_s, enable_categorical=True) if (do_test and x_te_df is not None and bm_te_s is not None) else None
            bx = xgb.train(xgb_params, dtr, num_boost_round=args.n_trees)
            oof_xgb[va_m] = _row_zscore(bx.predict(dva).reshape(len(va_idx_l), 500))
            if dte is not None and te_xgb is not None:
                te_xgb += _row_zscore(bx.predict(dte).reshape(len(bundle.test_df), 500)) / 10.0
            del dtr, bx
            if args.dual_deg and oof_xgb_deg is not None and w_deg_tr is not None:
                dtr_d = xgb.DMatrix(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], base_margin=bm_tr_s[valid_tr], weight=w_deg_tr, enable_categorical=True)
                bx_d = xgb.train(xgb_params, dtr_d, num_boost_round=args.n_trees)
                oof_xgb_deg[va_m] = _row_zscore(bx_d.predict(dva).reshape(len(va_idx_l), 500))
                if dte is not None and te_xgb_deg is not None:
                    te_xgb_deg += _row_zscore(bx_d.predict(dte).reshape(len(bundle.test_df), 500)) / 10.0
                del dtr_d, bx_d
            del dva, dte

            # 3B: LightGBM (Uniform + optional DEG-weighted)
            ltr = lgb.Dataset(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], init_score=bm_tr_s[valid_tr], free_raw_data=True)
            bl = lgb.train(lgb_params, ltr, num_boost_round=args.n_trees)
            oof_lgb[va_m] = _row_zscore((bm_va_s + bl.predict(x_va_df)).reshape(len(va_idx_l), 500))
            if do_test and x_te_df is not None and bm_te_s is not None and te_lgb is not None:
                te_lgb += _row_zscore((bm_te_s + bl.predict(x_te_df)).reshape(len(bundle.test_df), 500)) / 10.0
            del ltr, bl
            if args.dual_deg and oof_lgb_deg is not None and w_deg_tr is not None:
                ltr_d = lgb.Dataset(x_tr_df.loc[valid_tr], label=y_tr_1d[valid_tr], init_score=bm_tr_s[valid_tr], weight=w_deg_tr, free_raw_data=True)
                bl_d = lgb.train(lgb_params, ltr_d, num_boost_round=args.n_trees)
                oof_lgb_deg[va_m] = _row_zscore((bm_va_s + bl_d.predict(x_va_df)).reshape(len(va_idx_l), 500))
                if do_test and x_te_df is not None and bm_te_s is not None and te_lgb_deg is not None:
                    te_lgb_deg += _row_zscore((bm_te_s + bl_d.predict(x_te_df)).reshape(len(bundle.test_df), 500)) / 10.0
                del ltr_d, bl_d

            # 3C: CatBoost (Uniform + optional DEG-weighted)
            if not args.skip_catboost and oof_cat is not None:
                cat_cols = ["tg_family", "line", "gene"]
                x_tr_cb = x_tr_df.loc[valid_tr].copy()
                x_va_cb = x_va_df.copy()
                for cc in cat_cols:
                    x_tr_cb[cc] = x_tr_cb[cc].astype(int)
                    x_va_cb[cc] = x_va_cb[cc].astype(int)
                p_tr_cb = Pool(x_tr_cb, label=y_tr_1d[valid_tr], baseline=bm_tr_s[valid_tr], cat_features=cat_cols)
                p_va_cb = Pool(x_va_cb, baseline=bm_va_s, cat_features=cat_cols)
                p_te_cb = None
                if do_test and x_te_df is not None and bm_te_s is not None:
                    x_te_cb = x_te_df.copy()
                    for cc in cat_cols:
                        x_te_cb[cc] = x_te_cb[cc].astype(int)
                    p_te_cb = Pool(x_te_cb, baseline=bm_te_s, cat_features=cat_cols)
                    del x_te_cb
                cb_kw = {"task_type": "GPU"} if (args.gpu_trees and use_cuda) else {"task_type": "CPU", "thread_count": 8}
                cb = CatBoostRegressor(
                    iterations=args.cb_iters, learning_rate=0.03, depth=args.cb_depth, l2_leaf_reg=60.0,
                    random_seed=42 + f, verbose=False, **cb_kw,
                )
                cb.fit(p_tr_cb)
                oof_cat[va_m] = _row_zscore(cb.predict(p_va_cb).reshape(len(va_idx_l), 500))
                if p_te_cb is not None and te_cat is not None:
                    te_cat += _row_zscore(cb.predict(p_te_cb).reshape(len(bundle.test_df), 500)) / 10.0
                del p_tr_cb, cb
                if args.dual_deg and oof_cat_deg is not None and w_deg_tr is not None:
                    p_tr_cbd = Pool(x_tr_cb, label=y_tr_1d[valid_tr], baseline=bm_tr_s[valid_tr], weight=w_deg_tr, cat_features=cat_cols)
                    cb_d = CatBoostRegressor(
                        iterations=args.cb_iters, learning_rate=0.03, depth=args.cb_depth, l2_leaf_reg=60.0,
                        random_seed=142 + f, verbose=False, **cb_kw,
                    )
                    cb_d.fit(p_tr_cbd)
                    oof_cat_deg[va_m] = _row_zscore(cb_d.predict(p_va_cb).reshape(len(va_idx_l), 500))
                    if p_te_cb is not None and te_cat_deg is not None:
                        te_cat_deg += _row_zscore(cb_d.predict(p_te_cb).reshape(len(bundle.test_df), 500)) / 10.0
                    del p_tr_cbd, cb_d
                del x_tr_cb, x_va_cb, p_va_cb, p_te_cb

        del x_tr_df, x_va_df, x_te_df
        gc.collect()
        print(f"    Fold {f:02d} trees done ({time.perf_counter()-tf:.1f}s), training GPU neural heads...", flush=True)

        # Neural Stage-3 inputs (shared across 3D MLPs & 3E CrossGeneTransformer)
        x_mlp_f = _concat_src_for_mlp(mlp_static_va, src_6_f)
        if args.use_complex_eb and c_eb_oof is not None and t_eb_oof is not None and c_eb_norm_oof is not None:
            eb_va_stack = np.stack([
                c_eb_oof.astype(np.float32),
                np.broadcast_to(c_eb_norm_oof.astype(np.float32)[:, None], c_eb_oof.shape),
                (c_eb_oof - oof_s2).astype(np.float32),
                t_eb_oof.astype(np.float32),
            ], axis=-1)
            x_mlp_f = np.concatenate([x_mlp_f, eb_va_stack], axis=-1)
        if args.use_eda_feats and crms_f is not None and cfpos_f is not None:
            eda_va_3d = np.broadcast_to(eda_va.astype(np.float32)[:, None, :], (len(eda_va), 500, 5))
            col_va_3d = np.stack([crms_f[lines_idx], cfpos_f[lines_idx]], axis=-1)
            x_mlp_f = np.concatenate([x_mlp_f, eda_va_3d, col_va_3d], axis=-1)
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

        u_tr_t = torch.from_numpy(u_mat_va[tr_m].astype(np.float32))

        def _train_neural_refiner(
            arch: str, pure_pearson: bool, n_seeds: int, n_epochs: int, lr: float, bs: int,
            noise_robust: bool = False,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            b_tr_u = torch.ones_like(b_tr_t) if pure_pearson else b_tr_t
            b_va_u = torch.ones_like(b_va_t) if pure_pearson else b_va_t
            b_te_u = (torch.ones_like(b_te_t) if pure_pearson else b_te_t) if b_te_t is not None else None
            va_s, te_s = [], []
            amp_ok = use_cuda and (arch == "xform") and torch.cuda.is_bf16_supported()
            swa_start = int(n_epochs * 0.72) if noise_robust else n_epochs + 1
            for s_i in range(n_seeds):
                torch.manual_seed(42 + f * 10 + s_i * 101 + (777 if arch == "xform" else 0) + (333 if noise_robust else 0))
                if arch == "xform":
                    net: nn.Module = CrossGeneTransformerMetaRefiner(
                        x_tr_t.shape[-1], d_model=args.xform_dim, n_heads=4, n_layers=args.xform_layers
                    ).to(device)
                else:
                    net = DirectPearsonGeneRefiner(x_tr_t.shape[-1]).to(device)
                swa_state: dict[str, torch.Tensor] | None = None
                swa_n = 0
                opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.07 if noise_robust else 0.05)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
                n_tr = len(x_tr_t)
                for ep in range(n_epochs):
                    net.train()
                    perm = torch.randperm(n_tr)
                    for st in range(0, n_tr, bs):
                        idx = perm[st : st + bs]
                        opt.zero_grad(set_to_none=True)
                        xb = x_tr_t[idx].to(device)
                        if noise_robust:
                            xb = xb + 0.04 * torch.randn_like(xb)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                            pred, delta = net(
                                xb, p_tr_t[idx].to(device),
                                b_tr_u[idx].to(device), l_tr_t[idx].to(device),
                            )
                            yt_b = y_tr_t[idx].to(device)
                            mt_b = m_tr_t[idx].to(device)
                            if pure_pearson:
                                loss = _pearson_loss_torch(pred.float(), yt_b, mt_b) + (0.03 if noise_robust else 0.02) * (delta.float() ** 2).mean()
                                if noise_robust:
                                    ub = u_tr_t[idx].to(device)
                                    ulm_drift = ((delta.float() * ub).sum(dim=1) ** 2).mean()
                                    loss = loss + 0.05 * ulm_drift
                            else:
                                mse = (((pred.float() - yt_b) ** 2) * mt_b).sum() / mt_b.sum().clamp(min=1.0)
                                loss = 0.5 * _pearson_loss_torch(pred.float(), yt_b, mt_b) + 0.5 * mse + 0.02 * (delta.float() ** 2).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                        opt.step()
                    sched.step()
                    if ep >= swa_start:
                        with torch.no_grad():
                            if swa_state is None:
                                swa_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                            else:
                                for k, v in net.state_dict().items():
                                    swa_state[k].mul_(swa_n / (swa_n + 1.0)).add_(v.detach(), alpha=1.0 / (swa_n + 1.0))
                            swa_n += 1
                if swa_state is not None:
                    net.load_state_dict(swa_state)
                net.eval()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                        vp = net(x_va_t.to(device), p_va_t.to(device), b_va_u.to(device), l_va_t.to(device))[0]
                    va_s.append(_row_zscore(vp.float().cpu().numpy().astype(np.float64)))
                    if do_test and x_te_t is not None and p_te_t is not None and b_te_u is not None and l_te_t is not None:
                        chunks = []
                        for cs in range(0, len(x_te_t), 256):
                            ce = min(cs + 256, len(x_te_t))
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                                cp = net(x_te_t[cs:ce].to(device), p_te_t[cs:ce].to(device), b_te_u[cs:ce].to(device), l_te_t[cs:ce].to(device))[0]
                            chunks.append(cp.float().cpu().numpy().astype(np.float64))
                        te_s.append(_row_zscore(np.vstack(chunks)))
            return _row_zscore(np.mean(va_s, axis=0)), (_row_zscore(np.mean(te_s, axis=0)) if te_s else None)

        # 3D: Hybrid & Pure-Pearson 15k MLPs
        if not args.only_pxform:
            vh, th = _train_neural_refiner("mlp", False, args.mlp_seeds, args.mlp_epochs, 2.5e-3, 128)
            oof_mlp_h[va_m] = vh
            if do_test and te_mlp_h is not None and th is not None:
                te_mlp_h += th / 10.0

            vp, tp = _train_neural_refiner("mlp", True, args.mlp_seeds, args.mlp_epochs, 2.5e-3, 128)
            oof_mlp_p[va_m] = vp
            if do_test and te_mlp_p is not None and tp is not None:
                te_mlp_p += tp / 10.0

        # 3E: Joint 500-Gene Cross-Gene Transformer Meta-Refiner!
        if not args.only_pxform and not args.skip_xform and oof_xform is not None:
            vx, tx = _train_neural_refiner("xform", False, args.xform_seeds, args.xform_epochs, 1.8e-3, 64)
            oof_xform[va_m] = vx
            if do_test and te_xform is not None and tx is not None:
                te_xform += tx / 10.0

        # 3F: Noise-Robust Pure-Pearson Cross-Gene Transformer (SWA + u_lm orthogonality lock + jitter)
        if args.pure_xform and oof_pxform is not None:
            vpx, tpx = _train_neural_refiner("xform", True, args.xform_seeds, max(args.xform_epochs, 24), 1.5e-3, 64, noise_robust=True)
            oof_pxform[va_m] = vpx
            if do_test and te_pxform is not None and tpx is not None:
                te_pxform += tpx / 10.0

        del x_mlp_f, x_tr_t, x_va_t, x_te_t, src_6_f
        if use_cuda:
            torch.cuda.empty_cache()
        gc.collect()

        tg_f = [tg_va[i] for i in va_idx_l]
        parts = [
            f"XGB={score_predictions(y_va[va_m], oof_xgb[va_m], tg_f, scored_genes):.5f}",
            f"LGB={score_predictions(y_va[va_m], oof_lgb[va_m], tg_f, scored_genes):.5f}",
        ]
        if oof_xgb_deg is not None:
            parts.append(f"dXGB={score_predictions(y_va[va_m], oof_xgb_deg[va_m], tg_f, scored_genes):.5f}")
        if oof_lgb_deg is not None:
            parts.append(f"dLGB={score_predictions(y_va[va_m], oof_lgb_deg[va_m], tg_f, scored_genes):.5f}")
        if oof_cat is not None:
            parts.append(f"CAT={score_predictions(y_va[va_m], oof_cat[va_m], tg_f, scored_genes):.5f}")
        if oof_cat_deg is not None:
            parts.append(f"dCAT={score_predictions(y_va[va_m], oof_cat_deg[va_m], tg_f, scored_genes):.5f}")
        parts.append(f"HybMLP={score_predictions(y_va[va_m], oof_mlp_h[va_m], tg_f, scored_genes):.5f}")
        parts.append(f"PureMLP={score_predictions(y_va[va_m], oof_mlp_p[va_m], tg_f, scored_genes):.5f}")
        if oof_xform is not None:
            parts.append(f"XForm={score_predictions(y_va[va_m], oof_xform[va_m], tg_f, scored_genes):.5f}")
        if oof_pxform is not None:
            parts.append(f"PureXForm={score_predictions(y_va[va_m], oof_pxform[va_m], tg_f, scored_genes):.5f}")
        print(f"  Fold {f:02d} ({time.perf_counter()-tf:5.1f}s): S2={r_s2[va_m].mean():.5f} -> " + " | ".join(parts), flush=True)

    # Assemble all Stage-3 heads for nested L2-regularized per-line simplex blend
    if args.only_pxform and oof_pxform is not None:
        head_names = ["PureXForm"]
        oof_heads = [oof_pxform]
        te_heads = [_row_zscore(te_pxform)] if (do_test and te_pxform is not None) else None
    else:
        head_names = ["XGB", "LGB"]
        oof_heads = [oof_xgb, oof_lgb]
        te_heads = [_row_zscore(te_xgb), _row_zscore(te_lgb)] if (do_test and te_xgb is not None and te_lgb is not None) else None
        if oof_xgb_deg is not None:
            head_names.append("dXGB")
            oof_heads.append(oof_xgb_deg)
            if te_heads is not None and te_xgb_deg is not None:
                te_heads.append(_row_zscore(te_xgb_deg))
        if oof_lgb_deg is not None:
            head_names.append("dLGB")
            oof_heads.append(oof_lgb_deg)
            if te_heads is not None and te_lgb_deg is not None:
                te_heads.append(_row_zscore(te_lgb_deg))
        if oof_cat is not None:
            head_names.append("CAT")
            oof_heads.append(oof_cat)
            if te_heads is not None and te_cat is not None:
                te_heads.append(_row_zscore(te_cat))
        if oof_cat_deg is not None:
            head_names.append("dCAT")
            oof_heads.append(oof_cat_deg)
            if te_heads is not None and te_cat_deg is not None:
                te_heads.append(_row_zscore(te_cat_deg))
        head_names.extend(["HybMLP", "PureMLP"])
        oof_heads.extend([oof_mlp_h, oof_mlp_p])
        if te_heads is not None and te_mlp_h is not None and te_mlp_p is not None:
            te_heads.extend([_row_zscore(te_mlp_h), _row_zscore(te_mlp_p)])
        if oof_xform is not None:
            head_names.append("XForm")
            oof_heads.append(oof_xform)
            if te_heads is not None and te_xform is not None:
                te_heads.append(_row_zscore(te_xform))
        if oof_pxform is not None:
            head_names.append("PureXForm")
            oof_heads.append(oof_pxform)
            if te_heads is not None and te_pxform is not None:
                te_heads.append(_row_zscore(te_pxform))

    def _fit_kl_simplex(a_v: np.ndarray, g_v: np.ndarray, tau_kl: float = 5e-4) -> np.ndarray:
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

    v_h, a_h, g_h = _precompute_row_stats(oof_heads, y_va, tg_va, scored_genes)
    oof_master = np.zeros_like(oof_s2)
    te_master = np.zeros_like(te_heads[0]) if te_heads is not None else None
    te_lines_arr = bundle.test_df["line"].to_numpy() if te_heads is not None else None
    blend_weights: dict[str, dict[str, float]] = {}

    for ln in SCORED_LINES:
        lm = lines_arr == ln
        for f in range(10):
            tr, va = lm & (fold_ids != f) & v_h, lm & (fold_ids == f)
            w_f = _fit_kl_simplex(a_h[tr], g_h[tr], tau_kl=args.kl_blend)
            oof_master[va] = sum(float(wk) * p[va] for wk, p in zip(w_f, oof_heads))
        w_full = _fit_kl_simplex(a_h[lm & v_h], g_h[lm & v_h], tau_kl=args.kl_blend)
        blend_weights[ln] = {name: round(float(val), 3) for name, val in zip(head_names, w_full)}
        if te_master is not None and te_heads is not None and te_lines_arr is not None:
            te_l = te_lines_arr == ln
            te_master[te_l] = sum(float(wk) * p[te_l] for wk, p in zip(w_full, te_heads))

    oof_master = _row_zscore(oof_master)
    if te_master is not None:
        te_master = _row_zscore(te_master)

    mt, rt = score_predictions(y_va, oof_master, tg_va, scored_genes, return_per_entry=True)
    wins_s2 = sum(1 for f in range(10) if rt[fold_ids == f].mean() > r_s2[fold_ids == f].mean())
    pl = {ln: round(float(rt[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}

    print(f"\n=== Master v3 Summary ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  Stage 1 (L2 Rich Gate) : {m_l2:.5f}")
    print(f"  Stage 2 (+1D u_lm)     : {m_s2:.5f} ({m_s2 - m_l2:+.5f})")
    for name, arr in zip(head_names, oof_heads):
        mh, rh = score_predictions(y_va, arr, tg_va, scored_genes, return_per_entry=True)
        plh = {ln: round(float(rh[lines_arr == ln].mean()), 4) for ln in SCORED_LINES}
        print(f"  Stage 3 {name:8s}       : {mh:.5f} | {plh}")
    print(f"  >>> MASTER BLEND       : {mt:.5f} (vs S2={mt - m_s2:+.5f} [{wins_s2}/10]) | {pl}")
    print(f"  Per-line weights: {blend_weights}")

    # Paired 904-gene Private-LB bootstrap vs SUB-049 (if cached & same split)
    p47_path = oof_dir / "level3_tri_12m_oof.npz"
    p48_path = oof_dir / "level3_tri_12m_hybrid_v2_oof.npz"
    if not args.group_kfold and p47_path.exists() and p48_path.exists():
        p49_oof = _row_zscore(
            0.5 * np.load(p47_path)["preds"].astype(np.float64)
            + 0.5 * np.load(p48_path)["preds"].astype(np.float64)
        )
        m49, r49 = score_predictions(y_va, p49_oof, tg_va, scored_genes, return_per_entry=True)
        dm, ds, odds = _paired_gene_bootstrap(rt, r49, meta_va["target_gene"].to_numpy())
        print(f"  Bootstrap vs SUB-049 ({m49:.5f}): delta={dm:+.5f} +/- {ds:.5f} | win_odds={odds*100:.2f}%", flush=True)

    if args.save_oof:
        out_dict = {
            "val_idx": val_idx,
            "preds": oof_master.astype(np.float32),
            "fold_ids": fold_ids,
            "k_scored": k_scored,
        }
        for name, arr in zip(head_names, oof_heads):
            out_dict[f"preds_{name.lower()}"] = arr.astype(np.float32)
        if te_heads is not None:
            for name, arr in zip(head_names, te_heads):
                out_dict[f"te_{name.lower()}"] = arr.astype(np.float32)
        np.savez_compressed(oof_dir / args.save_oof, **out_dict)
        print(f"Saved OOF bundle: {oof_dir / args.save_oof}")

    if do_test and args.save_sub and te_master is not None:
        out_path, report = write_test_submission(bundle, te_master, args.save_sub)
        print(f"\nSaved validated submission (NOT submitted): {out_path}")
        for k, v in report.items():
            print(f"  {k}: {v}")
        if args.log:
            exp_id = append_experiment_row(
                title=f"master_v3_{len(tags)}m_{'+'.join(head_names)}",
                model_family="MasterV3_MultiFamily",
                cv_scheme="cross_line_10fold",
                cv_pearson=mt,
                script="scripts/level3_master_v3.py",
                notes=f"tags={tags}; weights={blend_weights}; per_line={pl}",
            )
            append_submission_row(
                exp_id=exp_id,
                filename=args.save_sub,
                cv_pearson=mt,
                notes=f"master_v3_{len(tags)}m; constant_rows={report['n_constant_rows']}",
            )


if __name__ == "__main__":
    main()

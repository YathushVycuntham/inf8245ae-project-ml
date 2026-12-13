"""Generate candidate publication-grade figures for the INF8245AE project report.

Produces seven deterministic, data-driven figures in ``report/images/``:
  Early-Stage & Diagnostic Plots (how we discovered each improvement):
    1. ``fig0_eda_lines_and_corr.png``: Cell-line amplitude shift (extra_line vs scored),
       n_cells pooling-noise correlation, and 6x6 cross-line same-gene Pearson heatmap.
    2. ``fig_diag_pc1_subspace.png``: Residual PCA discovery (line_mean_response == PC1,
       sign-flip error decomposition on hard RPE1 entries) and before/after subspace lift.
    3. ``fig_diag_cv_and_bioaug.png``: Exact k_scored distribution match (test.csv vs 10-fold CV)
       and paired before/after BioAug lift stratified by k_scored in {1, 2, 3}.

  Core Theory, Progression & Stopping Plots:
    4. ``fig1_double_descent_ridge.png``: Closed-form model-wise double descent in
       cross-line linear regression (p crossing n) vs. training-LOO-optimal Ridge L2.
    5. ``fig2_cv_lb_progression.png``: Curriculum-linked modeling ladder + monotonic
       CV vs. Public LB alignment across all submitted entries.
    6. ``fig3_ncells_noise_ceiling.png``: Empirical n_cells pooling-noise ceiling and
       high-n_cells cross-line biological plateau (justifying the stopping criterion).
    7. ``fig4_moe_weights_and_a3_xgb.png``: Learned Level-2 per-line weights + Level-3
       Assignment-3 to_long Residual XGBoost early-stopping curve & feature gains.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd

from knockdown.cv import iter_splits
from knockdown.models.base import SourceLookup, impute_source_matrix
from knockdown.runner import load_data_bundle
from scripts.bayesian_stack import (
    _apply_gated_simplex,
    _build_gate_features,
    _fit_gated_simplex,
    _precompute_row_stats,
    _row_zscore,
)
from scripts.kaggle_gpu_swa_grok_resnet import SCORED_LINES, score_pearson

OUT_DIR = Path("report/images")
ALL_LINES = ["K562", "RPE1", "Jurkat", "HepG2", "HCT116", "HEK293T"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
        }
    )


def make_fig0_eda_lines_and_corr(bundle) -> None:
    """Early-stage data audit: extra_line amplitude shift + 6x6 cross-line correlation."""
    meta = bundle.meta
    sc_idx = bundle.context.scored_col_idx
    x_sc = bundle.x_all[:, sc_idx].astype(np.float64)

    # Per-entry RMS over valid scored genes
    rms_all = np.sqrt(np.nanmean(x_sc**2, axis=1))
    log_nc = np.log10(np.maximum(meta["n_cells"].to_numpy(dtype=np.float64), 1.0))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # Panel A: Per-line RMS distribution + corr(log10(n_cells), RMS)
    box_data = []
    corrs_nc = []
    medians = []
    for ln in ALL_LINES:
        m = (meta["line"] == ln).to_numpy()
        vals = rms_all[m]
        box_data.append(vals)
        medians.append(float(np.median(vals)))
        corrs_nc.append(float(np.corrcoef(log_nc[m], vals)[0, 1]))

    bp = ax1.boxplot(
        box_data,
        positions=np.arange(len(ALL_LINES)),
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
        whiskerprops={"color": "#444444", "linewidth": 1.2},
        capprops={"color": "#444444", "linewidth": 1.2},
    )
    box_colors = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#999999", "#BBBBBB"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#222222")

    ax1.axvline(3.5, color="#333333", ls="--", lw=1.3)
    ax1.text(1.5, 0.278, "Scored target lines\n(Replogle / Nadig)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#222222")
    ax1.text(4.5, 0.278, "extra_line\n(X-Atlas/Orion)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#555555")

    ax1.set_xticks(np.arange(len(ALL_LINES)))
    ax1.set_xticklabels([f"{ln}\n($r_n={r_nc:.2f}$)" for ln, r_nc in zip(ALL_LINES, corrs_nc)], fontsize=8.7)
    ax1.set_ylim(0.0, 0.295)
    ax1.set_ylabel("Per-entry response RMS (500 scored genes)")
    ax1.set_title("A. Response Amplitude Shift & $n_{\\mathrm{cells}}$ Noise ($r_n$)")

    # Panel B: 6x6 pairwise cross-line same-gene Pearson correlation heatmap
    by_line_gene: dict[str, dict[str, int]] = {ln: {} for ln in ALL_LINES}
    for idx, (ln, g) in enumerate(zip(meta["line"], meta["target_gene"])):
        by_line_gene[str(ln)][str(g)] = idx

    corr_mat = np.ones((len(ALL_LINES), len(ALL_LINES)), dtype=np.float64)
    n_pair = np.zeros((len(ALL_LINES), len(ALL_LINES)), dtype=int)
    for i, l1 in enumerate(ALL_LINES):
        for j, l2 in enumerate(ALL_LINES):
            if i == j:
                n_pair[i, j] = len(by_line_gene[l1])
                continue
            shared = sorted(set(by_line_gene[l1]).intersection(by_line_gene[l2]))
            n_pair[i, j] = len(shared)
            rs = []
            for g in shared:
                v1 = x_sc[by_line_gene[l1][g]]
                v2 = x_sc[by_line_gene[l2][g]]
                ok = np.isfinite(v1) & np.isfinite(v2)
                if np.sum(ok) >= 10:
                    a1, a2 = v1[ok], v2[ok]
                    s1, s2 = a1.std(), a2.std()
                    if s1 > 1e-12 and s2 > 1e-12:
                        rs.append(float(np.corrcoef(a1, a2)[0, 1]))
            corr_mat[i, j] = float(np.mean(rs)) if rs else np.nan

    masked = corr_mat.copy()
    np.fill_diagonal(masked, np.nan)
    im = ax2.imshow(masked, cmap="YlGnBu", vmin=0.18, vmax=0.46)
    ax2.grid(False)
    ax2.set_xticks(np.arange(len(ALL_LINES)))
    ax2.set_yticks(np.arange(len(ALL_LINES)))
    ax2.set_xticklabels(ALL_LINES, rotation=30, ha="right")
    ax2.set_yticklabels(ALL_LINES)
    ax2.set_title("B. Mean Same-Gene Cross-Line Pearson $r$")
    for i in range(len(ALL_LINES)):
        for j in range(len(ALL_LINES)):
            if i == j:
                ax2.text(j, i, "—", ha="center", va="center", color="#666666", fontsize=10)
            else:
                val = corr_mat[i, j]
                txt_col = "white" if val >= 0.36 else "#111111"
                ax2.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Mean entry Pearson $r$", fontsize=9.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig0_eda_lines_and_corr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        "Saved fig0_eda_lines_and_corr.png | "
        f"K562-Jurkat={corr_mat[0,2]:.3f}, RPE1-HepG2={corr_mat[1,3]:.3f}, RPE1-HEK293T={corr_mat[1,5]:.3f}"
    )


def make_fig_diag_pc1_subspace(bundle) -> None:
    """Mid-stage residual PCA diagnosis: line_mean == PC1, RPE1 sign-flip errors, and subspace lift."""
    meta = bundle.meta
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)
    x_sc = bundle.x_all[:, sc_idx].astype(np.float64)
    lm_df = bundle.context.line_mean_df.set_index("line")[scored_genes]

    # Load exact OOFs: Step 13 (pre-subspace), Step 16 (Cross-Attn + Subspace), Step 17 (+ BioAug)
    oof_dir = Path("experiments/oof")
    d13 = np.load(oof_dir / "step13_gpu_tg_svd160_aux_resnet_source_only_cross_line_10fold.npz")
    d16 = np.load(oof_dir / "step16_gpu_crossline_attn_subspace_source_only_cross_line_10fold.npz")
    d17 = np.load(oof_dir / "step17_gpu_bioaug_crossline_attn_source_only_cross_line_10fold.npz")

    val_idx = d13["val_idx"]
    meta_va = meta.iloc[val_idx].reset_index(drop=True)
    y_va = x_sc[val_idx]
    tg_va = meta_va["target_gene"].tolist()
    lines_va = meta_va["line"].to_numpy()

    p13 = d13["preds"].astype(np.float64)
    p16 = d16["preds"].astype(np.float64)
    p17 = d17["preds"].astype(np.float64)

    _, r13 = score_pearson(y_va, p13, tg_va, scored_genes)
    _, r16 = score_pearson(y_va, p16, tg_va, scored_genes)
    _, r17 = score_pearson(y_va, p17, tg_va, scored_genes)

    # Compute exact residual PC1 alignment with centered unit u_line across all 4 scored lines
    def _row_z(arr: np.ndarray) -> np.ndarray:
        m = np.nanmean(arr, axis=1, keepdims=True)
        s = np.nanstd(arr, axis=1, keepdims=True)
        return np.nan_to_num((arr - m) / np.maximum(s, 1e-8), nan=0.0)

    cos_res_vals = []
    u_line_map: dict[str, np.ndarray] = {}
    for ln in SCORED_LINES:
        ml = lines_va == ln
        u = lm_df.loc[ln].to_numpy(dtype=np.float64)
        u = u - u.mean()
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        u_line_map[ln] = u
        res = _row_z(y_va[ml]) - _row_z(p13[ml])
        pc1_res = np.linalg.svd(res - res.mean(axis=0, keepdims=True), full_matrices=False)[2][0]
        cos_res_vals.append(float(abs(np.dot(pc1_res, u))))

    # Diagnose hard RPE1 errors in Step 13 (r < 0.35) on matched row-zscored scale
    m_rpe = lines_va == "RPE1"
    u_rpe = u_line_map["RPE1"]
    y_rpe_z = _row_z(y_va[m_rpe])
    p13_rpe_z = _row_z(p13[m_rpe])
    r13_rpe = r13[m_rpe]
    c_true = y_rpe_z @ u_rpe
    c_pred = p13_rpe_z @ u_rpe
    hard = r13_rpe < 0.35
    sign_flip_hard = float(np.mean(np.sign(c_true[hard]) != np.sign(c_pred[hard])))
    sign_flip_easy = float(np.mean(np.sign(c_true[~hard]) != np.sign(c_pred[~hard])))

    # Orthogonal 499-D correlation on hard RPE1 entries
    y_perp = y_rpe_z[hard] - np.outer(c_true[hard], u_rpe)
    p_perp = p13_rpe_z[hard] - np.outer(c_pred[hard], u_rpe)
    r_perp_l = []
    for yt_row, yp_row in zip(y_perp, p_perp):
        if yt_row.std() > 1e-12 and yp_row.std() > 1e-12:
            r_perp_l.append(float(np.corrcoef(yt_row, yp_row)[0, 1]))
    mean_r_perp_hard = float(np.mean(r_perp_l))
    mean_r_hard = float(np.mean(r13_rpe[hard]))

    # Exact 1D oracle: replace ONLY the 1D u_line coordinate on matched z-scored scale
    p13_oracle = p13_rpe_z + np.outer(c_true - c_pred, u_rpe)
    tg_rpe = [tg_va[i] for i in np.where(m_rpe)[0]]
    rpe_before = float(np.mean(r13_rpe))
    rpe_oracle, _ = score_pearson(y_va[m_rpe], p13_oracle, tg_rpe, scored_genes)
    rpe_oracle_lift = rpe_oracle - rpe_before

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.08, 1.12]})

    # Panel A: RPE1 Step 13 true vs predicted 1D projection onto u_line (unit-variance scale)
    ax1.axhline(0, color="#666666", lw=1.0, ls="--")
    ax1.axvline(0, color="#666666", lw=1.0, ls="--")
    ax1.scatter(c_true[~hard], c_pred[~hard], s=14, alpha=0.40, color="#0072B2", label=f"Normal rows ($r \\geq 0.35$, flip={100*sign_flip_easy:.1f}%)")
    ax1.scatter(c_true[hard], c_pred[hard], s=32, alpha=0.90, color="#D55E00", edgecolor="black", lw=0.45, label=f"Hard errors ($r < 0.35$, flip={100*sign_flip_hard:.1f}%)")
    lim = float(np.percentile(np.abs(np.concatenate([c_true, c_pred])), 99.5)) * 1.06
    ax1.plot([-lim, lim], [-lim, lim], ":", color="#333333", lw=1.2)
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xlabel(r"True 1D projection $c = \tilde{y}^\top u_{\mathrm{RPE1}}$ (z-scored)")
    ax1.set_ylabel(r"Step 13 predicted $\hat{c} = \hat{y}^\top u_{\mathrm{RPE1}}$ (z-scored)")
    ax1.set_title(r"A. Hard RPE1 Errors Flip Sign Along Residual PC1 ($u_{\mathrm{line}}$)")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)
    diag_box = (
        f"Res. PC1 $\\approx u_{{\\mathrm{{line}}}}$ ($\\cos \\in [{min(cos_res_vals):.2f}, {max(cos_res_vals):.2f}]$)\n"
        f"Hard rows: $r = {mean_r_hard:.2f}$, but $r_\\perp = {mean_r_perp_hard:.2f}$\n"
        f"1D $u_{{\\mathrm{{RPE1}}}}$ oracle lift: $+{rpe_oracle_lift:.3f}$"
    )
    ax1.text(
        0.97,
        0.05,
        diag_box,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF8EC", "edgecolor": "#D55E00", "alpha": 0.95},
    )

    # Panel B: Per-line before/after jump (Step 13 -> Step 16 Subspace+Attn -> Step 17 +BioAug)
    s13_ln = [float(np.mean(r13[lines_va == ln])) for ln in SCORED_LINES]
    s16_ln = [float(np.mean(r16[lines_va == ln])) for ln in SCORED_LINES]
    s17_ln = [float(np.mean(r17[lines_va == ln])) for ln in SCORED_LINES]

    x = np.arange(len(SCORED_LINES))
    w = 0.25
    ax2.bar(x - w, s13_ln, width=w, color="#999999", edgecolor="#222222", lw=0.5, label="Step 13: Pre-Subspace ResNet (0.6602)")
    ax2.bar(x, s16_ln, width=w, color="#009E73", edgecolor="#222222", lw=0.5, label="Step 16: + $u_{\\mathrm{line}}$ Head & Cross-Attn (0.6626)")
    ax2.bar(x + w, s17_ln, width=w, color="#0072B2", edgecolor="#222222", lw=0.5, label="Step 17: + BioAug Dropout/Mixup (0.6661)")

    for i, (v13, v17) in enumerate(zip(s13_ln, s17_ln)):
        delta = v17 - v13
        ax2.text(i + w, v17 + 0.004, f"+{delta:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0072B2")

    ax2.set_xticks(x)
    ax2.set_xticklabels(SCORED_LINES)
    ax2.set_ylim(0.54, 0.748)
    ax2.set_ylabel("10-Fold OOF Mean Pearson $r$")
    ax2.set_title("B. Diagnosis-Driven Gains Across Cell Lines")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_diag_pc1_subspace.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved fig_diag_pc1_subspace.png | cos_res range=[{min(cos_res_vals):.3f},{max(cos_res_vals):.3f}], "
        f"hard flip={100*sign_flip_hard:.1f}%, r_perp={mean_r_perp_hard:.3f}, 1D oracle=+{rpe_oracle_lift:.4f}"
    )


def make_fig_diag_cv_and_bioaug(bundle) -> None:
    """Validation alignment (k_scored match) + paired BioAug lift by k_scored in {1, 2, 3}."""
    meta = bundle.meta
    test_df = bundle.test_df
    sc_set = set(SCORED_LINES)

    # Exact k_scored count for every row in test.csv
    train_scored_genes: dict[str, set[str]] = {}
    for ln, g in zip(meta["line"], meta["target_gene"]):
        if str(ln) in sc_set:
            train_scored_genes.setdefault(str(g), set()).add(str(ln))
    test_k = np.array(
        [len(train_scored_genes.get(str(g), set()) - {str(ln)}) for ln, g in zip(test_df["line"], test_df["target_gene"])]
    )

    oof_dir = Path("experiments/oof")
    d14 = np.load(oof_dir / "step14_gpu_tg_raw6546_aux_resnet_source_only_cross_line_10fold.npz")
    d18 = np.load(oof_dir / "step18_gpu_bioaug_raw6546_source_only_cross_line_10fold.npz")
    d16 = np.load(oof_dir / "step16_gpu_crossline_attn_subspace_source_only_cross_line_10fold.npz")
    d17 = np.load(oof_dir / "step17_gpu_bioaug_crossline_attn_source_only_cross_line_10fold.npz")

    val_idx = d17["val_idx"]
    cv_k = d17["k_scored"]
    meta_va = meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    tg_va = meta_va["target_gene"].tolist()

    _, r14 = score_pearson(y_va, d14["preds"].astype(np.float64), tg_va, scored_genes)
    _, r18 = score_pearson(y_va, d18["preds"].astype(np.float64), tg_va, scored_genes)
    _, r16 = score_pearson(y_va, d16["preds"].astype(np.float64), tg_va, scored_genes)
    _, r17 = score_pearson(y_va, d17["preds"].astype(np.float64), tg_va, scored_genes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Panel A: Exact k_scored distribution match (test.csv vs cross_line_10fold)
    ks = [1, 2, 3]
    test_pct = [100.0 * float(np.mean(test_k == k)) for k in ks]
    cv_pct = [100.0 * float(np.mean(cv_k == k)) for k in ks]
    x = np.arange(len(ks))
    w = 0.34
    b_cv = ax1.bar(x - w / 2, cv_pct, width=w, color="#0072B2", edgecolor="#222222", lw=0.6, label=f"10-Fold Cross-Line CV ($n={len(cv_k):,}$)")
    b_te = ax1.bar(x + w / 2, test_pct, width=w, color="#E69F00", edgecolor="#222222", lw=0.6, label=f"Competition test.csv ($n={len(test_k):,}$)")
    for bars in (b_cv, b_te):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"$k_{{\\mathrm{{scored}}}} = {k}$" for k in ks])
    ax1.set_ylim(0, 56)
    ax1.set_ylabel("Share of query rows (%)")
    ax1.set_title("A. Exact Source-Sparsity Match (CV vs. Test)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    # Panel B: BioAug lift stratified by k_scored in {1, 2, 3}
    diff_raw = [float(np.mean(r18[cv_k == k] - r14[cv_k == k])) for k in ks]
    diff_attn = [float(np.mean(r17[cv_k == k] - r16[cv_k == k])) for k in ks]
    overall_raw = float(np.mean(r18 - r14))
    overall_attn = float(np.mean(r17 - r16))

    x2 = np.arange(len(ks) + 1)
    vals_raw = diff_raw + [overall_raw]
    vals_attn = diff_attn + [overall_attn]

    br = ax2.bar(x2 - w / 2, vals_raw, width=w, color="#009E73", edgecolor="#222222", lw=0.6, label="Raw-6546 ResNet (Step 14 → 18)")
    ba = ax2.bar(x2 + w / 2, vals_attn, width=w, color="#D55E00", edgecolor="#222222", lw=0.6, label="Cross-Attn Subspace (Step 16 → 17)")
    for bars in (br, ba):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.0005, f"+{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.axvline(2.5, color="#555555", ls=":", lw=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"$k = {k}$" for k in ks] + ["Overall"])
    ax2.set_ylim(0, max(vals_raw) * 1.22)
    ax2.set_ylabel(r"10-Fold OOF Pearson Gain ($\Delta r$)")
    ax2.set_title("B. BioAug Gain (Line-Subset Dropout + Pathway Mixup)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_diag_cv_and_bioaug.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved fig_diag_cv_and_bioaug.png | Raw BioAug by k={[round(v,4) for v in diff_raw]} (all=+{overall_raw:.5f}), "
        f"Attn BioAug by k={[round(v,4) for v in diff_attn]} (all=+{overall_attn:.5f})"
    )


def make_fig1_double_descent(bundle) -> None:
    """Zero-stochasticity closed-form double descent on real K562 -> RPE1 pairs with exact LOO Ridge."""
    _, tr_idx, va_idx = list(iter_splits(bundle.meta, "provided_val"))[0]
    meta_tr = bundle.meta.iloc[tr_idx].reset_index(drop=True)
    meta_va = bundle.meta.iloc[va_idx].reset_index(drop=True)
    x_tr_raw = bundle.x_all[tr_idx]
    x_va_raw = bundle.x_all[va_idx]
    sc_idx = bundle.context.scored_col_idx
    scored_genes = list(bundle.context.scored_genes)

    # Impute source NaNs per line strictly inside train
    lookup = SourceLookup(meta_tr)
    x_imp = impute_source_matrix(x_tr_raw, fill_values=0.0)
    for ln, rows in lookup.line_rows.items():
        if not rows:
            continue
        sub = x_tr_raw[rows]
        cnt = np.sum(~np.isnan(sub), axis=0)
        col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
        nan_m = np.isnan(sub)
        if np.any(nan_m):
            x_imp[rows] = np.where(nan_m, col_m[None, :], sub)

    tr_by_g: dict[str, dict[str, int]] = {}
    for i, (ln, g) in enumerate(zip(meta_tr["line"], meta_tr["target_gene"])):
        tr_by_g.setdefault(str(g), {})[str(ln)] = i

    xs_tr_l, yt_tr_l = [], []
    for g, d in sorted(tr_by_g.items()):
        if "K562" in d and "RPE1" in d:
            xs_tr_l.append(x_imp[d["K562"]])
            yt_tr_l.append(x_tr_raw[d["RPE1"], sc_idx])
    xs_tr = np.vstack(xs_tr_l).astype(np.float64)
    yt_tr = np.nan_to_num(np.vstack(yt_tr_l).astype(np.float64), nan=0.0)

    xs_va_l, yt_va_l, tg_va_l = [], [], []
    for i, (ln, g) in enumerate(zip(meta_va["line"], meta_va["target_gene"])):
        if str(ln) == "RPE1" and str(g) in tr_by_g and "K562" in tr_by_g[str(g)]:
            xs_va_l.append(x_imp[tr_by_g[str(g)]["K562"]])
            yt_va_l.append(x_va_raw[i, sc_idx])
            tg_va_l.append(str(g))
    xs_va = np.vstack(xs_va_l).astype(np.float64)
    yt_va = np.vstack(yt_va_l).astype(np.float64)
    yt_va_clean = np.nan_to_num(yt_va, nan=0.0)

    n_tr, p_total = xs_tr.shape
    xm = xs_tr.mean(axis=0, keepdims=True)
    ym = yt_tr.mean(axis=0, keepdims=True)
    x_tr_c = xs_tr - xm
    x_va_c = xs_va - xm
    y_tr_c = yt_tr - ym

    p_grid = sorted(
        {
            12, 24, 48, 96, 160, 256, 330, 372,
            n_tr, n_tr + 25, n_tr + 80, n_tr + 200,
            900, 1400, 2200, 3600, 5000, p_total,
        }
    )

    # Exact closed-form training-set LOO grid (zero validation leakage!)
    lam_grid = np.logspace(-1, 4.5, 30)
    rng = np.random.default_rng(42)
    perms = [rng.permutation(p_total) for _ in range(5)]

    mse_ols, mse_ridge = [], []
    pear_ols, pear_ridge = [], []

    for p in p_grid:
        mo_l, mr_l, po_l, pr_l = [], [], [], []
        for perm in perms:
            cols = perm[:p]
            xtr = x_tr_c[:, cols]
            xva = x_va_c[:, cols]
            u, s, vt = np.linalg.svd(xtr, full_matrices=False)
            s2 = s * s
            uty = u.T @ y_tr_c
            xva_v = xva @ vt.T
            u2 = u * u

            # Min-norm OLS (lambda = 1e-6)
            lam_ols = 1e-6
            y_pred_ols = xva_v @ ((s / (s2 + lam_ols))[:, None] * uty) + ym

            # Select Ridge lambda strictly via exact closed-form training LOO MSE!
            best_loo = np.inf
            best_lam = lam_grid[0]
            for lam in lam_grid:
                filt = s2 / (s2 + lam)
                y_hat_tr = u @ (filt[:, None] * uty)
                h_diag = u2 @ filt
                denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
                loo_mse = float(np.mean(((y_tr_c - y_hat_tr) / denom) ** 2))
                if loo_mse < best_loo:
                    best_loo = loo_mse
                    best_lam = float(lam)

            y_pred_r = xva_v @ ((s / (s2 + best_lam))[:, None] * uty) + ym

            mo_l.append(float(np.mean((y_pred_ols - yt_va_clean) ** 2)))
            mr_l.append(float(np.mean((y_pred_r - yt_va_clean) ** 2)))
            po_l.append(score_pearson(yt_va, y_pred_ols, tg_va_l, scored_genes)[0])
            pr_l.append(score_pearson(yt_va, y_pred_r, tg_va_l, scored_genes)[0])

        mse_ols.append(float(np.mean(mo_l)))
        mse_ridge.append(float(np.mean(mr_l)))
        pear_ols.append(float(np.mean(po_l)))
        pear_ridge.append(float(np.mean(pr_l)))

    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.5))

    # Subtle background zones making the three regimes immediately legible
    ax.axvspan(10, n_tr * 0.72, color="#E8F1F8", alpha=0.35, zorder=0)
    ax.axvspan(n_tr * 0.72, n_tr * 1.38, color="#FDEBD0", alpha=0.55, zorder=0)
    ax.axvspan(n_tr * 1.38, 8200, color="#E8F6EE", alpha=0.40, zorder=0)

    ax.plot(p_grid, pear_ridge, "-", color="#0072B2", lw=3.0, zorder=4)
    ax.plot(p_grid, pear_ols, "--", color="#D55E00", lw=2.4, zorder=3)
    ax.axvline(n_tr, color="#444444", ls=":", lw=1.5, zorder=2)

    # Highlight the two key operating points cleanly
    ax.scatter([n_tr], [pear_ols[p_grid.index(n_tr)]], s=65, color="#D55E00", edgecolor="black", zorder=5)
    ax.scatter([p_total], [pear_ridge[-1]], s=75, color="#0072B2", edgecolor="black", zorder=5)

    # Direct on-plot callouts (zero overlap with curves!)
    ax.text(55, 0.672, "Underparameterized\n($p < n$)", ha="center", va="top", fontsize=8.8, color="#335577")
    ax.text(n_tr, 0.672, "Interpolation crash\n($p = n = 392$)", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#994400")
    ax.text(2250, 0.672, "Overparameterized ($p \\gg n$)\nWhere Perturb-seq operates", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1E6B47")

    ax.annotate(
        "Ridge $L_2$ (exact train-LOO $\\lambda^*$)\nAvoids the crash & uses all 6,546 genes",
        xy=(1400, pear_ridge[p_grid.index(1400)]),
        xytext=(1150, 0.24),
        fontsize=8.9,
        fontweight="bold",
        color="#005288",
        arrowprops={"arrowstyle": "->", "color": "#0072B2", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#0072B2", "alpha": 0.96},
    )
    ax.annotate(
        "Unregularized min-norm fit ($\\lambda \\to 0$)\nCrashes at $p = n$, then rebounds for $p \\gg n$",
        xy=(n_tr, pear_ols[p_grid.index(n_tr)]),
        xytext=(14, 0.14),
        fontsize=8.8,
        color="#A84300",
        arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#D55E00", "alpha": 0.96},
    )

    ax.set_xscale("log")
    ax.set_xlim(11, 7800)
    ax.set_ylim(0.03, 0.695)
    ax.set_xticks([20, 100, 392, 1000, 6546])
    ax.set_xticklabels(["20", "100", "392 ($n$)", "1,000", "6,546 (all)"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of input source genes $p$ (log scale)")
    ax.set_ylabel("Validation Mean Pearson $r$ (K562 → RPE1)")
    ax.set_title("Why All 6,546 Genes + $L_2$ Regularization Work in Our Favor", pad=10)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_double_descent_ridge.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved fig1_double_descent_ridge.png | n_tr={n_tr}, peak OLS MSE={max(mse_ols):.3f} at "
        f"p={p_grid[int(np.argmax(mse_ols))]}, p=6546 OLS r={pear_ols[-1]:.4f}, Ridge r={pear_ridge[-1]:.4f}"
    )


def make_fig2_cv_lb_progression() -> None:
    """Curriculum-linked modeling ladder + exact monotonic CV vs. Public LB scatter."""
    sub_df = pd.read_csv("submissions/registry.csv")
    submitted = sub_df.loc[sub_df["submitted"].astype(str) == "True"].copy()
    submitted = submitted.dropna(subset=["cv_pearson", "lb_pearson"]).reset_index(drop=True)

    ladder = [
        ("Step 0: Anchor Mean (Lec 1)", 0.43967, "#999999"),
        ("Step 1: n_cells Weighted Mean", 0.45832, "#999999"),
        ("Step 2: Cross-Line Ridge (Lec 2)", 0.62573, "#56B4E9"),
        ("Step 30: Multi-View GP (Lec 11–12)", 0.64884, "#56B4E9"),
        ("Step 11–12: PureAux ResNets", 0.66335, "#009E73"),
        ("Step 16: Cross-Attn + u_line Head", 0.66676, "#009E73"),
        ("Step 17–18: BioAug ResNets", 0.67139, "#E69F00"),
        ("SUB-050: 6-Pillar Clean Master", 0.67666, "#0072B2"),
        ("SUB-049: 12-Model LB Max (#1)", 0.67717, "#D55E00"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.32, 1.02]})

    labels = [x[0] for x in ladder]
    scores = [x[1] for x in ladder]
    colors = [x[2] for x in ladder]
    y_pos = np.arange(len(ladder))

    bars = ax1.barh(y_pos, scores, color=colors, edgecolor="#222222", linewidth=0.6, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.7)
    ax1.invert_yaxis()
    ax1.set_xlim(0.40, 0.720)
    ax1.set_xlabel("10-Fold Cross-Line CV Mean Pearson")
    ax1.set_title("A. Curriculum-Driven Modeling Progression")
    for bar, sc in zip(bars, scores):
        ax1.text(sc + 0.003, bar.get_y() + bar.get_height() / 2, f"{sc:.5f}", va="center", fontsize=8.5, fontweight="bold")

    cvs = submitted["cv_pearson"].to_numpy(dtype=np.float64)
    lbs = submitted["lb_pearson"].to_numpy(dtype=np.float64)
    names = [str(f).split("_")[0] for f in submitted["filename"]]
    corr_cl = float(np.corrcoef(cvs, lbs)[0, 1])
    mean_off = float(np.mean(lbs - cvs))

    xs = np.linspace(cvs.min() - 0.004, cvs.max() + 0.004, 100)
    ax2.plot(xs, xs + mean_off, "--", color="#666666", lw=1.6, label=f"LB = CV + {mean_off:.4f} ($r = {corr_cl:.4f}$)")

    other_mask = np.array([nm not in {"SUB-049", "SUB-050"} for nm in names])
    ax2.scatter(cvs[other_mask], lbs[other_mask], s=55, color="#0072B2", edgecolor="black", zorder=4, label="Prior submissions")
    for cv_v, lb_v, nm in zip(cvs, lbs, names):
        if nm == "SUB-049":
            ax2.scatter([cv_v], [lb_v], s=140, marker="*", color="#D55E00", edgecolor="black", zorder=6, label=f"SUB-049 (12m #1 LB: {lb_v:.5f})")
        elif nm == "SUB-050":
            ax2.scatter([cv_v], [lb_v], s=85, marker="D", color="#009E73", edgecolor="black", zorder=5, label=f"SUB-050 (6-Pillar: {lb_v:.5f})")

    annotations = {
        "SUB-004": (7, -9, False),
        "SUB-013": (7, -9, False),
        "SUB-017": (-44, 5, False),
        "SUB-027": (-48, 3, False),
        "SUB-041": (9, -12, True),
        "SUB-050": (-58, 12, True),
        "SUB-049": (-54, 24, True),
    }
    for cv_v, lb_v, nm in zip(cvs, lbs, names):
        if nm in annotations:
            dx, dy, arrow = annotations[nm]
            kw = {"arrowprops": {"arrowstyle": "-", "color": "#555555", "lw": 0.7}} if arrow else {}
            ax2.annotate(nm, (cv_v, lb_v), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold" if nm in {"SUB-049", "SUB-050"} else "normal", **kw)

    ax2.set_xlim(cvs.min() - 0.004, cvs.max() + 0.009)
    ax2.set_ylim(lbs.min() - 0.004, lbs.max() + 0.008)
    ax2.set_xlabel("Nested 10-Fold CV Pearson")
    ax2.set_ylabel("Kaggle Public LB Pearson")
    ax2.set_title(f"B. Monotonic CV → Public LB Alignment ($n={len(cvs)}$)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_cv_lb_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig2_cv_lb_progression.png | n_submitted={len(cvs)}, corr(CV,LB)={corr_cl:.5f}")


def make_fig3_ncells_ceiling(bundle, oof_stack: np.ndarray, val_idx: np.ndarray) -> None:
    """Empirical n_cells pooling-noise ceiling & cross-line biological plateau."""
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()
    nc_va = meta_va["n_cells"].to_numpy(dtype=np.float64)

    _, r = score_pearson(y_va, oof_stack, tg_va, scored_genes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    line_colors = {"K562": "#0072B2", "RPE1": "#009E73", "Jurkat": "#D55E00", "HepG2": "#CC79A7"}

    # Panel A: Pearson vs n_cells across quantile bins with clean log ticks
    edges = np.quantile(nc_va, np.linspace(0.0, 1.0, 9))
    mids, r_all = [], []
    for i in range(len(edges) - 1):
        m = (nc_va >= edges[i]) & (nc_va <= edges[i + 1] if i == len(edges) - 2 else nc_va < edges[i + 1])
        mids.append(float(np.median(nc_va[m])))
        r_all.append(float(np.mean(r[m])))
    for ln in SCORED_LINES:
        ml = lines_arr == ln
        e_l = np.quantile(nc_va[ml], np.linspace(0.0, 1.0, 7))
        mx, ry = [], []
        for i in range(len(e_l) - 1):
            m = ml & (nc_va >= e_l[i]) & (nc_va <= e_l[i + 1] if i == len(e_l) - 2 else nc_va < e_l[i + 1])
            mx.append(float(np.median(nc_va[m])))
            ry.append(float(np.mean(r[m])))
        ax1.plot(mx, ry, "o-", lw=1.7, ms=4.0, alpha=0.88, color=line_colors[ln], label=ln)

    ax1.plot(mids, r_all, "s--", lw=2.5, ms=5.5, color="#111111", label="All 4 lines (mean)")
    ax1.axhspan(0.745, 0.765, color="#999999", alpha=0.16, label="Cross-line plateau (~0.75–0.76)")
    ax1.set_xscale("log")
    ax1.set_xticks([20, 50, 100, 200, 500, 1000])
    ax1.xaxis.set_major_formatter(ScalarFormatter())
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Target perturbation cell count $n_{\\mathrm{cells}}$ (log scale)")
    ax1.set_ylabel("OOF Mean Pearson $r$")
    ax1.set_title("A. Performance vs. Pseudobulk Pooling Noise ($n_{\\mathrm{cells}}$)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.4)

    # Panel B: Noisiest 20% vs Overall vs Cleanest 20% vs Empirical n_cells Ceiling
    noisy_v, all_v, clean_v, ceil_v = [], [], [], []
    for ln in SCORED_LINES:
        ml = lines_arr == ln
        q20, q80 = np.quantile(nc_va[ml], [0.20, 0.80])
        noisy_v.append(float(np.mean(r[ml & (nc_va <= q20)])))
        all_v.append(float(np.mean(r[ml])))
        clean_v.append(float(np.mean(r[ml & (nc_va >= q80)])))

        y_var = np.nanvar(y_va[ml], axis=1)
        inv_n = 1.0 / np.maximum(nc_va[ml], 1.0)
        ok = y_var < np.quantile(y_var, 0.95)
        slope, intercept = np.polyfit(inv_n[ok], y_var[ok], 1)
        slope, intercept = max(slope, 0.0), max(intercept, 1e-8)
        ceil_v.append(float(np.mean(np.sqrt(intercept / (intercept + slope * inv_n)))))

    x = np.arange(len(SCORED_LINES))
    w = 0.20
    ax2.bar(x - 1.5 * w, noisy_v, width=w, color="#E69F00", label="Noisiest 20% ($n_{\\mathrm{cells}}$)")
    ax2.bar(x - 0.5 * w, all_v, width=w, color="#0072B2", label="Overall OOF")
    ax2.bar(x + 0.5 * w, clean_v, width=w, color="#009E73", label="Cleanest 20% ($n_{\\mathrm{cells}}$)")
    ax2.bar(x + 1.5 * w, ceil_v, width=w, color="#BBBBBB", edgecolor="#333333", hatch="//", label="Empirical $n_{\\mathrm{cells}}$ ceiling")

    for i, (av, cv) in enumerate(zip(all_v, ceil_v)):
        pct = 100.0 * av / cv
        ax2.text(i + 0.5 * w, cv + 0.014, f"{pct:.0f}%\nof ceil.", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(SCORED_LINES)
    ax2.set_ylim(0.30, 1.02)
    ax2.set_ylabel("Mean Pearson $r$")
    ax2.set_title("B. Fraction of Irreducible $n_{\\mathrm{cells}}$ Ceiling Captured")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_ncells_noise_ceiling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_ncells_noise_ceiling.png")


def make_fig4_weights_and_xgb(mean_weights: dict[str, list[float]]) -> None:
    """6-pillar Level-2 router specialization + DynBeta Stage-3 scaling & gene-disjoint gains."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.4, 4.4), gridspec_kw={"width_ratios": [1.18, 1.0, 1.05]}
    )

    model_names = [
        "Step 2: Ridge",
        "Step 30: Multi-View GP",
        "Step 17: BioAug Attn",
        "Step 18: BioAug Raw",
        "Step 21: Unified MoE-3",
        "Step 26: Unified MoE-4",
    ]
    colors = ["#999999", "#CC79A7", "#56B4E9", "#009E73", "#0072B2", "#E69F00"]
    x = np.arange(len(SCORED_LINES))
    bottom = np.zeros(len(SCORED_LINES))
    for m_i, (m_name, col) in enumerate(zip(model_names, colors)):
        vals = np.array([mean_weights[ln][m_i] for ln in SCORED_LINES])
        ax1.bar(x, vals, bottom=bottom, width=0.58, color=col, edgecolor="white", lw=0.8, label=m_name)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 0.08:
                ax1.text(xi, b + v / 2, f"{100*v:.0f}%", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels(SCORED_LINES)
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel("Mean Level-2 Simplex Weight")
    ax1.set_title("A. 6-Pillar Per-Line Specialization")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.9, frameon=False)

    # Panel B: Exact Gene-Disjoint 10-Fold Audit of DynBeta XGB (0% target_gene overlap!)
    ts = [0, 40, 100, 200]
    cvs_xgb = [0.67490, 0.67577, 0.67626, 0.67646]
    ax2.plot(ts, cvs_xgb, "o-", color="#0072B2", lw=2.3, ms=6, label="Stage 3A: DynBeta XGB")
    ax2.axhline(0.67490, color="#666666", ls="--", lw=1.2, label="Stage 2 (+1D $u_{\\mathrm{lm}}$: 0.67490)")
    ax2.axhline(0.67666, color="#D55E00", ls=":", lw=1.8, label="Stage 3 Tri Blend (0.67666)")
    ax2.scatter([200], [0.67646], s=95, color="#0072B2", edgecolor="black", zorder=5)
    ax2.set_xlabel("Boosting rounds $t$ (DynBeta margin)")
    ax2.set_ylabel("Gene-Disjoint 10-Fold CV Pearson")
    ax2.set_title("B. DynBeta Scaling on Unseen Genes")
    ax2.set_ylim(0.67465, 0.67690)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    # Panel C: Top-6 total_gain features from strict gene-disjoint audit of SUB-050
    feats = ["gene\n(A3 categorical)", "source_mean\n(A3 source)", "tg_family\n(gene prefix)", "diff_moe_raw", "std_all_z\n(model uncert.)", "row_std_nn_z"]
    gains = [36.11, 11.23, 5.99, 5.47, 4.19, 3.47]
    y_p = np.arange(len(feats))
    bar_cols = ["#009E73", "#56B4E9", "#E69F00", "#0072B2", "#D55E00", "#888888"]
    bars = ax3.barh(y_p, gains, color=bar_cols, height=0.62, edgecolor="#222222", lw=0.5)
    ax3.set_yticks(y_p)
    ax3.set_yticklabels(feats, fontsize=8.4)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 43.0)
    ax3.set_xlabel("Share of Total Split Gain (%)")
    ax3.set_title("C. Stage-3 XGB Top Feature Gains")
    for b, g_v in zip(bars, gains):
        ax3.text(g_v + 0.7, b.get_y() + b.get_height() / 2, f"{g_v:.1f}%", va="center", fontsize=8.3, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_moe_weights_and_a3_xgb.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_moe_weights_and_a3_xgb.png")


def main() -> None:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_data_bundle()

    # Early-stage & diagnostic plots
    make_fig0_eda_lines_and_corr(bundle)
    make_fig_diag_pc1_subspace(bundle)
    make_fig_diag_cv_and_bioaug(bundle)

    # Core theory, progression, ceiling & architecture plots
    make_fig1_double_descent(bundle)
    make_fig2_cv_lb_progression()

    # Compute exact 6-pillar SUB-050 Level-2 weights + SUB-050 OOF for Figures 3 and 4
    oof_dir = Path("experiments/oof")
    keys = ["s2", "s30", "s17", "s18", "s21", "s26"]
    tags = {
        "s2": "step2_cross_line_ridge_source_only",
        "s30": "step30_cpu_multiview_gp_source_only",
        "s17": "step17_gpu_bioaug_crossline_attn_source_only",
        "s18": "step18_gpu_bioaug_raw6546_source_only",
        "s21": "step21_gpu_unified_moe_source_only",
        "s26": "step26_gpu_unified_moe4_source_only",
    }
    data = {k: np.load(oof_dir / f"{tags[k]}_cross_line_10fold.npz") for k in keys}
    d50 = np.load(oof_dir / "level3_tri_6m_oof.npz")
    val_idx, fold_ids, k_scored = data["s17"]["val_idx"], data["s17"]["fold_ids"], data["s17"]["k_scored"]
    meta_va = bundle.meta.iloc[val_idx].reset_index(drop=True)
    y_va = bundle.x_all[val_idx][:, bundle.context.scored_col_idx].astype(np.float64)
    scored_genes = list(bundle.context.scored_genes)
    tg_va = meta_va["target_gene"].tolist()
    lines_arr = meta_va["line"].to_numpy()

    b_df = bundle.context.baseline_df.set_index("line")[list(bundle.context.gene_cols)]
    b_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    g2c = {g: i for i, g in enumerate(bundle.context.gene_cols)}
    b_expr = np.array(
        [
            b_log[str(ln)][g2c[str(g)]] if str(g) in g2c else 0.0
            for ln, g in zip(meta_va["line"], meta_va["target_gene"])
        ],
        dtype=np.float64,
    )
    b_expr = (b_expr - b_expr.mean()) / max(float(b_expr.std()), 1e-6)

    loaded = [_row_zscore(data[k]["preds"].astype(np.float64)) for k in keys]
    z = _build_gate_features(k_scored, [None] * len(keys), loaded, b_expr)
    v, a, g = _precompute_row_stats(loaded, y_va, tg_va, scored_genes)
    mean_weights: dict[str, list[float]] = {}
    for ln in SCORED_LINES:
        lm = lines_arr == ln
        ws = []
        for f in range(10):
            tr, va = lm & (fold_ids != f) & v, lm & (fold_ids == f)
            th = _fit_gated_simplex(a[tr], g[tr], z[tr], l2_gate=0.30)
            lg = z[va] @ th
            lg -= lg.max(axis=1, keepdims=True)
            w = np.exp(lg) / np.exp(lg).sum(axis=1, keepdims=True)
            ws.append(w.mean(axis=0))
        mean_weights[ln] = np.mean(ws, axis=0).tolist()

    make_fig3_ncells_ceiling(bundle, d50["preds"].astype(np.float64), val_idx)
    make_fig4_weights_and_xgb(mean_weights)


if __name__ == "__main__":
    main()

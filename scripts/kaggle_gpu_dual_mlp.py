"""Kaggle T4 GPU Trainer — Step 7: Dual-Channel Direct-Pearson-Loss FiLM Residual MLP Ensemble.

Runs exact 10-fold Cross-Line Stratified CV (matching local ``src/knockdown/cv.py`` bit-for-bit)
with 5 seeds per fold (50 models total), saving:
  - ``step7_gpu_dual_mlp_source_only_cross_line_10fold.npz`` (OOF preds + epistemic variance)
  - ``SUB-007_step7_gpu_dual_mlp.csv`` (50-model bagged test prediction)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

SCORED_LINES: tuple[str, ...] = ("K562", "RPE1", "Jurkat", "HepG2")
EXTRA_LINES: tuple[str, ...] = ("HCT116", "HEK293T")
ALL_LINES: tuple[str, ...] = (*SCORED_LINES, *EXTRA_LINES)
META_COLS: tuple[str, ...] = (
    "id",
    "line",
    "target_gene",
    "target_symbol",
    "n_cells",
    "fold",
    "extra_line",
)


def find_data_dir() -> Path:
    for root in (Path("/kaggle/input"), Path("data/raw")):
        if root.exists():
            for path in root.rglob("test.csv"):
                return path.parent
    raise FileNotFoundError("Could not locate test.csv under /kaggle/input or data/raw.")


def make_cross_line_folds(
    meta_df: pd.DataFrame,
    n_splits: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Exact replica of ``knockdown.cv.make_cross_line_folds`` for 1-to-1 OOF alignment."""
    folds = np.full(len(meta_df), -1, dtype=np.int64)
    scored_mask = ~meta_df["extra_line"].to_numpy(dtype=bool)
    scored_meta = meta_df.loc[scored_mask]

    line_to_idx = {line: i for i, line in enumerate(SCORED_LINES)}
    counts = np.zeros((n_splits, len(SCORED_LINES)), dtype=np.int64)
    totals = np.zeros(n_splits, dtype=np.int64)

    gene_groups = scored_meta.groupby("target_gene", sort=True)
    multi_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for gene, grp in gene_groups:
        if len(grp) < 2:
            continue
        items = [(int(idx), line_to_idx[str(line)]) for idx, line in zip(grp.index, grp["line"])]
        multi_genes.append((len(items), str(gene), items))

    rng = np.random.default_rng(seed)
    multi_genes.sort(key=lambda x: (-x[0], x[1]))
    ordered_genes: list[tuple[int, str, list[tuple[int, int]]]] = []
    for m_val in sorted({g[0] for g in multi_genes}, reverse=True):
        bucket = [g for g in multi_genes if g[0] == m_val]
        perm = rng.permutation(len(bucket))
        ordered_genes.extend(bucket[i] for i in perm)

    for _, _, items in ordered_genes:
        used_folds: set[int] = set()
        item_perm = rng.permutation(len(items))
        for pos in item_perm:
            row_idx, line_idx = items[pos]
            best_fold = min(
                (f for f in range(n_splits) if f not in used_folds),
                key=lambda f: (int(counts[f, line_idx]), int(totals[f]), float(rng.random())),
            )
            folds[row_idx] = best_fold
            used_folds.add(best_fold)
            counts[best_fold, line_idx] += 1
            totals[best_fold] += 1
    return folds


def score_pearson(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(y_true), dtype=np.float64)
    for i in range(len(y_true)):
        mask = ~np.isnan(y_true[i])
        s_idx = gene_to_idx.get(target_genes[i])
        if s_idx is not None:
            mask[s_idx] = False
        yt = y_true[i, mask]
        yp = y_pred[i, mask]
        if yt.size < 2:
            scores[i] = 0.0
            continue
        yt_c = yt - yt.mean()
        yp_c = yp - yp.mean()
        denom = np.sqrt(np.dot(yt_c, yt_c) * np.dot(yp_c, yp_c))
        scores[i] = float(np.dot(yt_c, yp_c) / denom) if denom > 1e-12 else 0.0
    return float(np.mean(scores)), scores


def soft_row_norm(mat: np.ndarray, eps_q: float = 0.5) -> np.ndarray:
    nan_m = np.isnan(mat)
    cnt = np.sum(~nan_m, axis=1, keepdims=True)
    mean = np.nansum(mat, axis=1, keepdims=True) / np.maximum(cnt, 1)
    c = np.where(nan_m, 0.0, mat - mean)
    rms = np.sqrt(np.sum(c * c, axis=1, keepdims=True) / np.maximum(cnt, 1))
    eps = float(np.quantile(rms, eps_q)) if rms.size > 0 else 0.0
    return np.where(nan_m, 0.0, c / np.maximum(rms + eps, 1e-8))


class DualChannelFiLMResNet(nn.Module):
    """Separate learned encoders for scored vs extra_line 6,546-gene sources + FiLM ResBlocks."""

    def __init__(
        self,
        n_genes: int,
        n_scored: int,
        cond_dim: int,
        hidden_dim: int = 512,
        bottleneck_dim: int = 256,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.enc_scored = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(n_genes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.enc_extra = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(n_genes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gate = nn.Sequential(
            nn.Linear(cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)

        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.film1_g = nn.Linear(cond_dim, hidden_dim)
        self.film1_b = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.film1_g.weight)
        nn.init.ones_(self.film1_g.bias)
        nn.init.zeros_(self.film1_b.weight)
        nn.init.zeros_(self.film1_b.bias)

        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.film2_g = nn.Linear(cond_dim, hidden_dim)
        self.film2_b = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.film2_g.weight)
        nn.init.ones_(self.film2_g.bias)
        nn.init.zeros_(self.film2_b.weight)
        nn.init.zeros_(self.film2_b.bias)

        self.act = nn.SiLU()
        self.head_drop = nn.Dropout(dropout * 0.7)
        self.head = nn.Linear(hidden_dim, n_scored)

        # Direct line-conditioned skip weights on the 500 scored genes from both channels.
        self.skip_sc = nn.Linear(cond_dim, n_scored)
        self.skip_ex = nn.Linear(cond_dim, n_scored)
        self.skip_bias = nn.Linear(cond_dim, n_scored)
        nn.init.zeros_(self.skip_sc.weight)
        nn.init.constant_(self.skip_sc.bias, 0.4)
        nn.init.zeros_(self.skip_ex.weight)
        nn.init.constant_(self.skip_ex.bias, 0.2)
        nn.init.zeros_(self.skip_bias.weight)
        nn.init.zeros_(self.skip_bias.bias)

    def forward(
        self,
        x_sc: torch.Tensor,
        x_ex: torch.Tensor,
        skip_sc: torch.Tensor,
        skip_ex: torch.Tensor,
        has_sc: torch.Tensor,
        has_ex: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        if self.training:
            x_sc = x_sc + 0.05 * torch.randn_like(x_sc)
            x_ex = x_ex + 0.05 * torch.randn_like(x_ex)
            # Randomly drop extra channel when scored channel is present (simulates 9.5% test rows).
            drop_ex = (torch.rand_like(has_ex) < 0.12) & (has_sc > 0.5)
            has_ex = has_ex * (~drop_ex).float()

        h_sc = self.enc_scored(x_sc) * has_sc
        h_ex = self.enc_extra(x_ex) * has_ex
        logits = self.gate(cond)
        w = torch.softmax(logits, dim=-1)
        w_sc = w[:, 0:1] * has_sc
        w_ex = w[:, 1:2] * has_ex
        w_den = (w_sc + w_ex).clamp(min=1e-6)
        h = (w_sc * h_sc + w_ex * h_ex) / w_den + self.cond_proj(cond)

        h = self.act(h + self.block1(h))
        h = h * self.film1_g(cond) + self.film1_b(cond)
        h = self.act(h + self.block2(h))
        h = h * self.film2_g(cond) + self.film2_b(cond)

        delta = self.head(self.head_drop(h))
        skip = (
            skip_sc * self.skip_sc(cond) * has_sc
            + skip_ex * self.skip_ex(cond) * has_ex
            + self.skip_bias(cond)
        )
        return skip + delta


def masked_pearson_mse_loss(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    y_norm: torch.Tensor,
    mask: torch.Tensor,
    sample_w: torch.Tensor,
    mse_weight: float = 0.10,
) -> torch.Tensor:
    cnt = mask.sum(dim=1, keepdim=True).clamp(min=2.0)
    p_m = pred * mask
    y_m = y_true * mask
    p_mean = p_m.sum(dim=1, keepdim=True) / cnt
    y_mean = y_m.sum(dim=1, keepdim=True) / cnt
    p_c = (pred - p_mean) * mask
    y_c = (y_true - y_mean) * mask
    num = (p_c * y_c).sum(dim=1)
    p_ss = (p_c * p_c).sum(dim=1).clamp(min=1e-8)
    y_ss = (y_c * y_c).sum(dim=1).clamp(min=1e-8)
    pearson_loss = 1.0 - num / torch.sqrt(p_ss * y_ss)
    mse_row = (((pred - y_norm) ** 2) * mask).sum(dim=1) / cnt.squeeze(1)
    total = pearson_loss + mse_weight * mse_row
    return (total * sample_w).sum() / sample_w.sum().clamp(min=1e-8)


def build_dual_features(
    meta_q: pd.DataFrame,
    by_gene: dict[str, list[tuple[int, str, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    line_mean_unit: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tau_src: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_q = len(meta_q)
    n_feat = x_imp.shape[1]
    x_sc = np.zeros((n_q, n_feat), dtype=np.float32)
    x_ex = np.zeros((n_q, n_feat), dtype=np.float32)
    has_sc = np.zeros((n_q, 1), dtype=np.float32)
    has_ex = np.zeros((n_q, 1), dtype=np.float32)
    # 4 target_line + 6 src rel + 6 stress projs + 6 src rms + 3 baseline = 25 dims
    cond = np.zeros((n_q, 25), dtype=np.float32)

    scored_set = set(SCORED_LINES)
    tline_to_i = {ln: i for i, ln in enumerate(SCORED_LINES)}
    aline_to_i = {ln: i for i, ln in enumerate(ALL_LINES)}

    for i, (t_line, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        t_str = str(t_line)
        g_str = str(g)
        if t_str in tline_to_i:
            cond[i, tline_to_i[t_str]] = 1.0

        num_sc = np.zeros(n_feat, dtype=np.float64)
        den_sc = 0.0
        num_ex = np.zeros(n_feat, dtype=np.float64)
        den_ex = 0.0
        src_lines_seen: list[str] = []

        for r_idx, s_line, nc in by_gene.get(g_str, ()):
            if s_line == t_str:
                continue
            rel = nc / (nc + tau_src)
            v_norm = x_imp[r_idx] / line_rms[s_line]
            src_lines_seen.append(s_line)
            if s_line in scored_set:
                num_sc += rel * v_norm
                den_sc += rel
            else:
                num_ex += rel * v_norm
                den_ex += rel

            slot = aline_to_i[s_line]
            cond[i, 4 + slot] = rel
            lm_u = line_mean_unit.get(s_line)
            if lm_u is not None:
                cond[i, 10 + slot] = float(np.dot(v_norm, lm_u)) / 10.0
            cond[i, 16 + slot] = float(np.sqrt(np.mean(v_norm * v_norm)))

        if den_sc > 0.0:
            x_sc[i] = (num_sc / den_sc).astype(np.float32)
            has_sc[i, 0] = 1.0
        if den_ex > 0.0:
            x_ex[i] = (num_ex / den_ex).astype(np.float32)
            has_ex[i, 0] = 1.0

        g_col = gene_to_col.get(g_str)
        if g_col is not None and t_str in baseline_log:
            b_tgt = float(baseline_log[t_str][g_col])
            b_srcs = [float(baseline_log[sl][g_col]) for sl in src_lines_seen if sl in baseline_log]
            b_src_mean = float(np.mean(b_srcs)) if b_srcs else b_tgt
            cond[i, 22] = b_tgt / 5.0
            cond[i, 23] = b_src_mean / 5.0
            cond[i, 24] = float(np.clip(b_tgt / max(b_src_mean, 0.05), 0.0, 3.0) / 3.0)

    skip_sc = x_sc[:, scored_col_idx]
    skip_ex = x_ex[:, scored_col_idx]
    return x_sc, x_ex, skip_sc, skip_ex, has_sc, has_ex, cond


def row_zscore(arr: np.ndarray) -> np.ndarray:
    c = arr - np.mean(arr, axis=1, keepdims=True)
    std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    return c / np.maximum(std, 1e-8)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    data_dir = find_data_dir()
    print("Data dir:", data_dir)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=0)
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    gene_cols = [c for c in train_df.columns if c not in META_COLS]
    gene_to_col = {g: i for i, g in enumerate(gene_cols)}
    scored_col_idx = np.array([gene_to_col[g] for g in scored_genes], dtype=np.int64)

    meta_df = train_df[list(META_COLS)].copy()
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32, copy=True)

    b_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")[gene_cols]
    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")[gene_cols]
    line_mean_unit = {}
    for ln in lm_df.index:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)

    n_splits = 10
    n_seeds = 5
    epochs = 55
    batch_size = 256
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=42)

    val_idx_list: list[np.ndarray] = []
    oof_pred_list: list[np.ndarray] = []
    oof_var_list: list[np.ndarray] = []
    fold_id_list: list[np.ndarray] = []
    k_scored_list: list[np.ndarray] = []
    test_preds_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

    scored_gene_to_idx = {g: i for i, g in enumerate(scored_genes)}
    query_cols = ["id", "line", "target_gene", "target_symbol"]

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]

        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]
        meta_va = meta_df.iloc[va_idx][query_cols].reset_index(drop=True)

        # Build fold-only source index and per-line imputation + RMS scaling.
        by_gene: dict[str, list[tuple[int, str, float]]] = {}
        line_rows: dict[str, list[int]] = {ln: [] for ln in ALL_LINES}
        for r_i, (ln, g, nc) in enumerate(
            zip(meta_tr["line"], meta_tr["target_gene"], meta_tr["n_cells"])
        ):
            by_gene.setdefault(str(g), []).append((r_i, str(ln), float(nc)))
            line_rows[str(ln)].append(r_i)

        x_imp = np.nan_to_num(x_tr.astype(np.float64), nan=0.0)
        line_rms: dict[str, float] = {}
        for ln, rows in line_rows.items():
            if not rows:
                continue
            sub = x_tr[rows]
            cnt = np.sum(~np.isnan(sub), axis=0)
            col_m = np.where(cnt > 0, np.nansum(sub, axis=0) / np.maximum(cnt, 1), 0.0)
            nan_m = np.isnan(sub)
            if np.any(nan_m):
                x_imp[rows] = np.where(nan_m, col_m[None, :], sub)
            line_rms[ln] = max(float(np.sqrt(np.mean(x_imp[rows] ** 2))), 1e-6)

        # Training targets: strictly scored lines with >=1 source line.
        sc_mask = ~meta_tr["extra_line"].to_numpy(dtype=bool)
        meta_tr_sc = meta_tr.loc[sc_mask].reset_index(drop=True)
        y_tr_raw = x_tr[sc_mask][:, scored_col_idx].astype(np.float64)

        tr_feats = build_dual_features(
            meta_tr_sc, by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )
        has_any = (tr_feats[4][:, 0] > 0.5) | (tr_feats[5][:, 0] > 0.5)
        x_sc_tr = tr_feats[0][has_any]
        x_ex_tr = tr_feats[1][has_any]
        sk_sc_tr = tr_feats[2][has_any]
        sk_ex_tr = tr_feats[3][has_any]
        hs_tr = tr_feats[4][has_any]
        he_tr = tr_feats[5][has_any]
        cd_tr = tr_feats[6][has_any]

        meta_use = meta_tr_sc.loc[has_any].reset_index(drop=True)
        y_use_raw = y_tr_raw[has_any]
        y_use_norm = soft_row_norm(y_use_raw, 0.5).astype(np.float32)

        mask_arr = (~np.isnan(y_use_raw)).astype(np.float32)
        for r_i, tg in enumerate(meta_use["target_gene"]):
            s_i = scored_gene_to_idx.get(str(tg))
            if s_i is not None:
                mask_arr[r_i, s_i] = 0.0
        y_true_f32 = np.nan_to_num(y_use_raw, nan=0.0).astype(np.float32)
        nc_arr = meta_use["n_cells"].to_numpy(dtype=np.float32)
        sw_f32 = nc_arr / (nc_arr + 30.0)

        va_feats = build_dual_features(
            meta_va, by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )
        te_feats = build_dual_features(
            test_df[query_cols], by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )

        # Move fold tensors to GPU once.
        t_tr = [torch.from_numpy(a).to(device) for a in (
            x_sc_tr, x_ex_tr, sk_sc_tr, sk_ex_tr, hs_tr, he_tr, cd_tr,
            y_true_f32, y_use_norm, mask_arr, sw_f32,
        )]
        t_va = [torch.from_numpy(a).to(device) for a in va_feats]
        t_te = [torch.from_numpy(a).to(device) for a in te_feats]

        fold_va_seeds = []
        fold_te_seeds = []
        n_rows = len(x_sc_tr)

        for s_idx in range(n_seeds):
            seed = 42 + fold_id * 1000 + s_idx * 97
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)

            net = DualChannelFiLMResNet(
                n_genes=len(gene_cols),
                n_scored=len(scored_genes),
                cond_dim=cd_tr.shape[1],
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            net.train()
            for _ in range(epochs):
                perm = rng.permutation(n_rows)
                for start in range(0, n_rows, batch_size):
                    idx = perm[start : start + batch_size]
                    opt.zero_grad(set_to_none=True)
                    out = net(
                        t_tr[0][idx], t_tr[1][idx], t_tr[2][idx], t_tr[3][idx],
                        t_tr[4][idx], t_tr[5][idx], t_tr[6][idx],
                    )
                    loss = masked_pearson_mse_loss(
                        out, t_tr[7][idx], t_tr[8][idx], t_tr[9][idx], t_tr[10][idx]
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

            net.eval()
            with torch.no_grad():
                p_va = net(*t_va).cpu().numpy().astype(np.float64)
                p_te = net(*t_te).cpu().numpy().astype(np.float64)
            fold_va_seeds.append(row_zscore(p_va))
            fold_te_seeds.append(row_zscore(p_te))

        va_stack = np.stack(fold_va_seeds, axis=0)
        va_mean = np.mean(va_stack, axis=0)
        va_var = np.mean(np.var(va_stack, axis=0), axis=1)
        te_mean = np.mean(np.stack(fold_te_seeds, axis=0), axis=0)
        test_preds_accum += te_mean / n_splits

        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        fold_sc, _ = score_pearson(
            y_va_true, va_mean, meta_va["target_gene"].tolist(), scored_genes
        )

        # Compute k_scored for this fold
        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]],
            dtype=np.int64,
        )

        val_idx_list.append(va_idx)
        oof_pred_list.append(va_mean)
        oof_var_list.append(va_var)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        print(f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): Pearson = {fold_sc:.5f}")

    all_val_idx = np.concatenate(val_idx_list)
    all_preds = np.vstack(oof_pred_list)
    all_var = np.concatenate(oof_var_list)
    all_fold_ids = np.concatenate(fold_id_list)
    all_k_scored = np.concatenate(k_scored_list)

    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_preds = all_preds[order]
    all_var = all_var[order]
    all_fold_ids = all_fold_ids[order]
    all_k_scored = all_k_scored[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    overall_sc, per_entry = score_pearson(
        y_oof_true, all_preds, meta_oof["target_gene"].tolist(), scored_genes
    )
    per_line = {
        ln: float(np.mean(per_entry[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }
    per_k = {
        int(k): float(np.mean(per_entry[all_k_scored == k]))
        for k in sorted(np.unique(all_k_scored))
    }
    print(f"\n=== 10-Fold OOF Dual-Channel FiLM MLP ({time.time() - t0:.1f}s) ===")
    print(f"Overall Mean Pearson: {overall_sc:.5f}")
    print("Per-line:", per_line)
    print("Per-k:", per_k)

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step7_gpu_dual_mlp_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx,
        preds=all_preds.astype(np.float32),
        pred_var=all_var.astype(np.float32),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
    )
    (out_dir / "metrics_step7_gpu_mlp.json").write_text(
        json.dumps(
            {
                "cv_scheme": "cross_line_10fold",
                "mean_pearson": overall_sc,
                "per_line": per_line,
                "per_k": per_k,
            },
            indent=2,
        )
    )

    sub_df = pd.concat(
        [
            test_df[["id"]].reset_index(drop=True),
            pd.DataFrame(test_preds_accum, columns=scored_genes),
        ],
        axis=1,
    )
    sub_path = out_dir / "SUB-007_step7_gpu_dual_mlp.csv"
    sub_df.to_csv(sub_path, index=False)
    n_const = int((sub_df[scored_genes].std(axis=1) <= 1e-12).sum())
    print(f"Saved {sub_path} ({sub_df.shape}), constant rows={n_const}")


if __name__ == "__main__":
    main()

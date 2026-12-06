"""Kaggle T4 GPU Trainer — Steps 17 & 18: Biologically Augmented Neural Pillars.

Upgrades both neural pillars of our parsimonious 5-pillar stack with our empirically
verified Perturb-seq biological augmentations (``+0.00494`` standalone / ``+0.00365``
blend on ``provided_val``) and a longer ``150``-epoch cosine schedule:
  1. Source-Line Subset Dropout (p=0.55, per-line drop=0.35, keep >= 1 observed line):
     simulates incomplete multi-line screening matching ``test.csv``'s ``k_scored`` shift.
  2. Top-20 Pathway-Neighbor Mixup (p=0.40, Beta(0.4, 0.4)):
     interpolates strictly between co-regulated perturbations in the same cell line.

Trains two complementary 10-fold Deep Ensembles on T4 GPU:
  - Model G (Step 17, 10 folds x 10 seeds x 150 ep = 100 nets):
      ``BioAug CrossLineAttnSubspace`` (SVD-160 + sk500 + 6-line Cross-Attn + c_delta*u_lm)
  - Model H (Step 18, 10 folds x 6 seeds x 150 ep = 60 nets):
      ``BioAug TGPriorRawResNet`` (uncompressed Raw-6546 + tg_71 + 21 cond)

Matches ``knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)`` bit-for-bit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.extmath import randomized_svd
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


def row_zscore(arr: np.ndarray) -> np.ndarray:
    c = arr - np.mean(arr, axis=1, keepdims=True)
    std = np.sqrt(np.mean(c * c, axis=1, keepdims=True))
    return c / np.maximum(std, 1e-8)


class CrossLineAttnSubspaceResNet(nn.Module):
    """Cross-Line Attention over observed source lines + Subspace line-mean residual head."""

    def __init__(
        self,
        line_feat_dim: int,
        base_in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        n_lines: int = 6,
        d_tok: int = 192,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
        in_dropout: float = 0.45,
    ) -> None:
        super().__init__()
        self.line_emb = nn.Embedding(n_lines, 32)
        self.tok_enc = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(line_feat_dim + 32, d_tok),
            nn.LayerNorm(d_tok),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.q_proj = nn.Sequential(
            nn.Linear(cond_dim + 71, d_tok),
            nn.SiLU(),
            nn.Linear(d_tok, d_tok),
        )
        self.k_proj = nn.Linear(d_tok, d_tok)
        self.v_proj = nn.Linear(d_tok, d_tok)
        self.scale = d_tok ** -0.5

        self.in_drop = nn.Dropout(in_dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(base_in_dim + d_tok, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fg = nn.Linear(cond_dim, hidden_dim)
        self.fb = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.fg.weight)
        nn.init.ones_(self.fg.bias)
        nn.init.zeros_(self.fb.weight)
        nn.init.zeros_(self.fb.bias)
        self.act = nn.SiLU()
        self.head_drop = nn.Dropout(dropout * 0.7)
        self.head = nn.Linear(hidden_dim, n_scored)
        self.aux_head = nn.Linear(hidden_dim, aux_dim)
        self.c_head = nn.Sequential(
            nn.Linear(hidden_dim + d_tok, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        line_toks: torch.Tensor,
        line_mask: torch.Tensor,
        x_base: torch.Tensor,
        tg_mat: torch.Tensor,
        cond: torch.Tensor,
        u_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_lines, _ = line_toks.shape
        l_ids = torch.arange(n_lines, device=line_toks.device).unsqueeze(0).expand(bsz, n_lines)
        tok_h = self.tok_enc(torch.cat([line_toks, self.line_emb(l_ids)], dim=-1))

        q = self.q_proj(torch.cat([cond, tg_mat], dim=-1)).unsqueeze(1)
        logits = (q * self.k_proj(tok_h)).sum(dim=-1) * self.scale
        logits = logits.masked_fill(line_mask <= 0.5, -1e9)
        attn = torch.softmax(logits, dim=-1).unsqueeze(-1)
        h_attn = (attn * self.v_proj(tok_h)).sum(dim=1)

        h = self.in_proj(torch.cat([self.in_drop(x_base), h_attn], dim=-1))
        h = self.act(h + self.res_block(h))
        h = h * self.fg(cond) + self.fb(cond)
        hd = self.head_drop(h)
        c_delta = self.c_head(torch.cat([hd, h_attn], dim=-1))
        out = self.head(hd) + c_delta * u_lm
        return out, self.aux_head(hd)


class PureAuxResNet(nn.Module):
    """Shallow-wide FiLM bottleneck ResNet (skip=none) for Raw-6546 pillar."""

    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        hidden_dim: int = 768,
        bottleneck_dim: int = 384,
        dropout: float = 0.15,
        in_dropout: float = 0.55,
    ) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(in_dropout)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.fg = nn.Linear(cond_dim, hidden_dim)
        self.fb = nn.Linear(cond_dim, hidden_dim)
        nn.init.zeros_(self.fg.weight)
        nn.init.ones_(self.fg.bias)
        nn.init.zeros_(self.fb.weight)
        nn.init.zeros_(self.fb.bias)
        self.act = nn.SiLU()
        self.head_drop = nn.Dropout(dropout * 0.7)
        self.head = nn.Linear(hidden_dim, n_scored)
        self.aux_head = nn.Linear(hidden_dim, aux_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(self.in_drop(x))
        h = self.act(h + self.res_block(h))
        h = h * self.fg(cond) + self.fb(cond)
        hd = self.head_drop(h)
        return self.head(hd), self.aux_head(hd)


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


def fit_tg_and_tok_basis(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tg_rank: int = 64,
    tok_rank: int = 96,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    x_norm = np.zeros_like(x_imp)
    for rows in line_rows.values():
        if rows:
            x_norm[rows] = soft_row_norm(x_imp[rows], 0.5)
    x_c = x_norm - x_norm.mean(axis=0, keepdims=True)
    _, s_g, vt_g = randomized_svd(x_c, n_components=tg_rank, random_state=seed)
    v_gene = vt_g.T * np.sqrt(np.maximum(s_g, 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.linalg.norm(v_gene, axis=1, keepdims=True), 1e-8)
    v_gene = (v_gene - v_gene.mean(axis=0, keepdims=True)) / np.maximum(
        v_gene.std(axis=0, keepdims=True), 1e-6
    )

    _, _, vt_tok = randomized_svd(x_c, n_components=tok_rank, random_state=seed)
    b_mat = np.column_stack([baseline_log[ln] for ln in ALL_LINES])
    b_mat = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(
        b_mat.std(axis=0, keepdims=True), 1e-6
    )
    tg_emb = {
        g: np.concatenate([v_gene[col_idx], b_mat[col_idx], [1.0]])
        for g, col_idx in gene_to_col.items()
    }
    return tg_emb, b_mat, vt_tok


def apply_line_subset_dropout(sm: torch.Tensor) -> torch.Tensor:
    """Vectorized Source-Line Subset Dropout (keep >= 1 observed line)."""
    keep_prob = torch.rand_like(sm)
    drop_ok = (sm.sum(dim=1, keepdim=True) >= 2.0) & (
        torch.rand(sm.shape[0], 1, device=sm.device) < 0.55
    )
    scores_k = torch.where(sm > 0.5, torch.rand_like(sm), torch.full_like(sm, -1.0))
    must_keep = torch.zeros_like(sm).scatter_(1, scores_k.argmax(dim=1, keepdim=True), 1.0)
    sm_aug = torch.where(drop_ok, sm * (keep_prob > 0.35).float(), sm)
    return torch.maximum(sm_aug, must_keep * sm)


def build_raw_agg(
    meta_df: pd.DataFrame,
    by_gene: dict[str, list[tuple[int, str, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    tau_src: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_q = len(meta_df)
    n_f = x_imp.shape[1]
    x_agg = np.zeros((n_q, n_f), dtype=np.float64)
    has = np.zeros(n_q, dtype=bool)
    sc_set = set(SCORED_LINES)
    for i, (tl, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
        ts, gs = str(tl), str(g)
        num = np.zeros(n_f, dtype=np.float64)
        den = 0.0
        for r_i, sl, nc in by_gene.get(gs, ()):
            if sl == ts:
                continue
            w = (0.85 if sl not in sc_set else 1.0) * (nc / (nc + tau_src))
            num += w * (x_imp[r_i] / line_rms[sl])
            den += w
        if den > 0.0:
            x_agg[i] = num / den
            has[i] = True
    return x_agg, has


def build_per_source_pack(
    meta_df: pd.DataFrame,
    by_gene: dict[str, list[tuple[int, str, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    xm: np.ndarray,
    vt_in: np.ndarray,
    vt_tok: np.ndarray,
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    b_mat: np.ndarray,
    line_mean_unit: dict[str, np.ndarray],
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    tg_emb: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tau_src: float = 30.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n = len(meta_df)
    src_z = np.zeros((n, 6, 160), dtype=np.float32)
    src_sk = np.zeros((n, 6, len(scored_col_idx)), dtype=np.float32)
    src_w = np.zeros((n, 6), dtype=np.float32)
    src_rel = np.zeros((n, 6), dtype=np.float32)
    src_st = np.zeros((n, 6), dtype=np.float32)
    src_tok = np.zeros((n, 6, 100), dtype=np.float32)
    src_mask = np.zeros((n, 6), dtype=np.float32)
    src_ridx = np.zeros((n, 6), dtype=np.int64)
    line_oh = np.zeros((n, 6), dtype=np.float32)
    base_3 = np.zeros((n, 3), dtype=np.float32)
    tg_m = np.zeros((n, 71), dtype=np.float32)
    u_mat = np.zeros((n, len(scored_col_idx)), dtype=np.float32)

    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}
    sc_set = set(SCORED_LINES)

    for i, (tl, g) in enumerate(zip(meta_df["line"], meta_df["target_gene"])):
        ts, gs = str(tl), str(g)
        u_mat[i] = u_lm_500[ts]
        line_oh[i, a2i[ts]] = 1.0
        gc = gene_to_col.get(gs)
        srcs: list[str] = []
        for r_i, sl, nc in by_gene.get(gs, ()):
            if sl == ts:
                continue
            s_slot = a2i[sl]
            rel = nc / (nc + tau_src)
            w = (0.85 if sl not in sc_set else 1.0) * rel
            vn = x_imp[r_i] / line_rms[sl]
            src_z[i, s_slot] = ((vn[None, :] - xm) @ vt_in.T)[0]
            src_sk[i, s_slot] = vn[scored_col_idx]
            src_w[i, s_slot] = w
            src_rel[i, s_slot] = rel
            src_st[i, s_slot] = float(np.dot(vn, line_mean_unit[sl])) / 10.0
            src_mask[i, s_slot] = 1.0
            src_ridx[i, s_slot] = r_i
            src_tok[i, s_slot, :96] = vn @ vt_tok.T
            src_tok[i, s_slot, 96] = rel
            src_tok[i, s_slot, 97] = float(np.dot(vn - vn.mean(), u_lm_6546[sl]))
            src_tok[i, s_slot, 98] = float(np.sqrt(np.mean(vn ** 2)))
            if gc is not None:
                src_tok[i, s_slot, 99] = b_mat[gc, s_slot]
            srcs.append(sl)
        if gc is not None:
            bt = float(baseline_log[ts][gc])
            bs = float(np.mean([baseline_log[s][gc] for s in srcs])) if srcs else bt
            base_3[i] = [bt / 5.0, bs / 5.0, float(np.clip(bt / max(bs, 0.05), 0.0, 3.0) / 3.0)]
            v_tg = tg_emb.get(gs)
            if v_tg is not None:
                tg_m[i] = v_tg
    return (
        src_z, src_sk, src_w, src_rel, src_st, src_tok,
        src_mask, src_ridx, line_oh, base_3, tg_m, u_mat,
    )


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
    scored_gene_to_idx = {g: i for i, g in enumerate(scored_genes)}

    meta_df = train_df[list(META_COLS)].copy()
    x_all = train_df[gene_cols].to_numpy(dtype=np.float32, copy=True)

    b_df = pd.read_csv(data_dir / "baseline_expression.csv").set_index("line")[gene_cols]
    baseline_log = {
        str(ln): np.nan_to_num(np.log1p(b_df.loc[ln].to_numpy(dtype=np.float64)), nan=0.0)
        for ln in b_df.index
    }
    lm_df = pd.read_csv(data_dir / "line_mean_response.csv").set_index("line")[gene_cols]
    line_mean_unit, u_lm_6546, u_lm_500 = {}, {}, {}
    for ln in lm_df.index:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)
        vc = v - v.mean()
        u_lm_6546[str(ln)] = vc / max(float(np.linalg.norm(vc)), 1e-8)
        v5 = v[scored_col_idx] - v[scored_col_idx].mean()
        u_lm_500[str(ln)] = v5 / max(float(np.linalg.norm(v5)), 1e-8)

    n_splits = 10
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=42)
    query_cols = ["id", "line", "target_gene", "target_symbol"]
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    val_idx_list, fold_id_list, k_scored_list = [], [], []
    oof_g_list, var_g_list = [], []
    oof_h_list, var_h_list = [], []
    te_g_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
    te_h_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

    for fold_id in range(n_splits):
        tf = time.time()
        va_idx = np.where(folds == fold_id)[0]
        tr_idx = np.where(folds != fold_id)[0]
        meta_tr = meta_df.iloc[tr_idx].reset_index(drop=True)
        x_tr = x_all[tr_idx]
        meta_va = meta_df.iloc[va_idx][query_cols].reset_index(drop=True)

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

        # Normalized per-row source table for fast Raw-6546 gather on GPU!
        x_src_norm = np.zeros_like(x_imp, dtype=np.float32)
        for ln, rows in line_rows.items():
            if rows:
                x_src_norm[rows] = (x_imp[rows] / line_rms[ln]).astype(np.float32)

        tg_emb, b_mat, vt_tok = fit_tg_and_tok_basis(
            x_imp, line_rows, baseline_log, gene_to_col, tg_rank=64, tok_rank=96, seed=42
        )

        xa_tr_all, has_tr = build_raw_agg(meta_tr, by_gene, x_imp, line_rms)
        meta_use = meta_tr.loc[has_tr].reset_index(drop=True)
        xa_u = xa_tr_all[has_tr]
        xm = np.mean(xa_u, axis=0, keepdims=True)
        xc = xa_u - xm
        u_in, s_in, vt_in = randomized_svd(xc, n_components=160, random_state=42)
        z_tr_ref = u_in * s_in[None, :]
        z_std = np.maximum(np.std(z_tr_ref, axis=0, keepdims=True), 1e-6)
        sk_std = np.maximum(np.std(xa_u[:, scored_col_idx], axis=0, keepdims=True), 1e-6)
        raw_std = np.maximum(np.std(xc, axis=0, keepdims=True), 1e-6)

        tr_pack = build_per_source_pack(
            meta_use, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        va_pack = build_per_source_pack(
            meta_va, by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )
        te_pack = build_per_source_pack(
            test_df[query_cols], by_gene, x_imp, line_rms, xm, vt_in, vt_tok, scored_col_idx,
            baseline_log, b_mat, line_mean_unit, u_lm_6546, u_lm_500, tg_emb, gene_to_col,
        )

        tk_std = np.maximum(tr_pack[5].std(axis=(0, 1), keepdims=True), 1e-6)
        tr_t = [torch.from_numpy(a).to(device) for a in tr_pack]
        va_t = [torch.from_numpy(a).to(device) for a in va_pack]
        te_t = [torch.from_numpy(a).to(device) for a in te_pack]
        t_tk_std = torch.from_numpy(tk_std.astype(np.float32)).to(device)
        tr_t[5] = tr_t[5] / t_tk_std
        va_t[5] = va_t[5] / t_tk_std
        te_t[5] = te_t[5] / t_tk_std

        t_z_std = torch.from_numpy(z_std.astype(np.float32)).to(device)
        t_sk_std = torch.from_numpy(sk_std.astype(np.float32)).to(device)
        t_xm = torch.from_numpy(xm.astype(np.float32)).to(device)
        t_raw_std = torch.from_numpy(raw_std.astype(np.float32)).to(device)
        t_x_src = torch.from_numpy(x_src_norm).to(device)  # (N_tr, 6546) ~200MB on T4!

        def agg_svd(pack_slice):
            sz, ssk, sw, srel, sst, stk, sm, _, loh, b3, tg, _ = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            z_a = (w_eff.unsqueeze(-1) * sz).sum(dim=1) / den / t_z_std
            sk_a = (w_eff.unsqueeze(-1) * ssk).sum(dim=1) / den / t_sk_std
            cd = torch.cat([loh, srel * sm, sst * sm, b3], dim=1)
            xb = torch.cat([z_a, sk_a, tg, cd], dim=1)
            return xb, cd, stk * sm.unsqueeze(-1), sm

        def agg_raw(pack_slice):
            _, _, sw, srel, sst, _, sm, sridx, loh, b3, tg, _ = pack_slice
            w_eff = sw * sm
            den = w_eff.sum(dim=1, keepdim=True).clamp(min=1e-8)
            raw_gather = t_x_src[sridx]  # (B, 6, 6546)
            raw_a = (w_eff.unsqueeze(-1) * raw_gather).sum(dim=1) / den
            raw_s = (raw_a - t_xm) / t_raw_std
            cd = torch.cat([loh, srel * sm, sst * sm, b3], dim=1)
            xr = torch.cat([raw_s, tg, cd], dim=1)
            return xr, cd

        # Targets
        y_raw = x_tr[has_tr][:, scored_col_idx].astype(np.float64)
        lines_use = meta_use["line"].to_numpy()
        y_all_tr = x_imp[has_tr]
        y_all_norm = np.zeros_like(y_all_tr)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_all_norm[ml] = soft_row_norm(y_all_tr[ml], 0.5)
        u_y, s_y, _ = randomized_svd(
            y_all_norm - y_all_norm.mean(axis=0, keepdims=True), n_components=256, random_state=42
        )
        yaux_tr = (u_y * s_y[None, :]).astype(np.float32)
        yaux_tr = yaux_tr / np.maximum(np.std(yaux_tr, axis=0, keepdims=True), 1e-6)

        y_norm = np.zeros_like(y_raw)
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_norm[ml] = soft_row_norm(y_raw[ml], 0.5)
        mask_arr = (~np.isnan(y_raw)).astype(np.float32)
        for ri, tg in enumerate(meta_use["target_gene"]):
            si = scored_gene_to_idx.get(str(tg))
            if si is not None:
                mask_arr[ri, si] = 0.0
        yt_f32 = np.nan_to_num(y_raw, 0.0).astype(np.float32)
        yn_f32 = y_norm.astype(np.float32)
        nc = meta_use["n_cells"].to_numpy(dtype=np.float32)
        rel_w = nc / (nc + 30.0)
        sw_f32 = np.where(meta_use["extra_line"].to_numpy(dtype=bool), 0.35 * rel_w, rel_w)

        t_yt = torch.from_numpy(yt_f32).to(device)
        t_yn = torch.from_numpy(yn_f32).to(device)
        t_m = torch.from_numpy(mask_arr).to(device)
        t_w = torch.from_numpy(sw_f32.astype(np.float32)).to(device)
        t_ya = torch.from_numpy(yaux_tr).to(device)

        # Pathway-Neighbor Top-20 indices (within same target cell line)
        line_ids = np.array([a2i[str(ln)] for ln in lines_use], dtype=np.int64)
        emb_knn = np.hstack([z_tr_ref / z_std, tr_pack[10][:, :64]])
        emb_knn /= np.maximum(np.linalg.norm(emb_knn, axis=1, keepdims=True), 1e-8)
        knn_idx = np.zeros((len(meta_use), 20), dtype=np.int64)
        for lv in range(6):
            pos = np.where(line_ids == lv)[0]
            if len(pos) <= 21:
                continue
            sim = emb_knn[pos] @ emb_knn[pos].T
            np.fill_diagonal(sim, -2.0)
            top_local = np.argpartition(-sim, kth=20, axis=1)[:, :20]
            knn_idx[pos] = pos[top_local]

        # Precompute val/test tensors for Model G and Model H
        xb_va, cd_va, tk_va, lm_va = agg_svd(va_t)
        xb_te, cd_te, tk_te, lm_te = agg_svd(te_t)
        xr_va, _ = agg_raw(va_t)
        xr_te, _ = agg_raw(te_t)

        n_rows = len(meta_use)
        batch_size = 256
        epochs = 150

        # --- Model G (Step 17): BioAug CrossLineAttnSubspace (10 seeds x 150 ep) ---
        va_g_seeds, te_g_seeds = [], []
        for s_idx in range(10):
            seed = 42 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            net = CrossLineAttnSubspaceResNet(
                line_feat_dim=100,
                base_in_dim=160 + len(scored_genes) + 71 + 21,
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.07)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            net.train()
            for _ in range(epochs):
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xb, cdb, tkb, lmb = agg_svd(slc)
                    tgb, ub = slc[10], slc[11]
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]
                    xb = xb + 0.10 * torch.randn_like(xb)
                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xb2, cdb2, tkb2, lmb2 = agg_svd(slc2)
                        xb = lam * xb + (1.0 - lam) * xb2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        tkb = lam * tkb + (1.0 - lam) * tkb2
                        lmb = torch.maximum(lmb, lmb2)
                        tgb = lam * tgb + (1.0 - lam) * slc2[10]
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]
                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net(tkb, lmb, xb, tgb, cdb, ub)
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                p_va = net(tk_va, lm_va, xb_va, va_t[10], cd_va, va_t[11])[0].cpu().numpy()
                p_te = net(tk_te, lm_te, xb_te, te_t[10], cd_te, te_t[11])[0].cpu().numpy()
            va_g_seeds.append(row_zscore(p_va.astype(np.float64)))
            te_g_seeds.append(row_zscore(p_te.astype(np.float64)))

        va_g_stack = np.stack(va_g_seeds, axis=0)
        va_g = np.mean(va_g_stack, axis=0)
        var_g = np.mean(np.var(va_g_stack, axis=0), axis=1)
        te_g = np.mean(np.stack(te_g_seeds, axis=0), axis=0)

        # --- Model H (Step 18): BioAug TGPriorRawResNet (6 seeds x 150 ep) ---
        va_h_seeds, te_h_seeds = [], []
        for s_idx in range(6):
            seed = 5042 + fold_id * 1000 + s_idx * 101
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            rng = np.random.default_rng(seed)
            net = PureAuxResNet(
                in_dim=xr_va.shape[1],
                cond_dim=21,
                n_scored=len(scored_genes),
                aux_dim=256,
                hidden_dim=768,
                bottleneck_dim=384,
                dropout=0.15,
                in_dropout=0.55,
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.08)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            net.train()
            for _ in range(epochs):
                perm = rng.permutation(n_rows)
                for st in range(0, n_rows, batch_size):
                    idx = perm[st : st + batch_size]
                    slc = [t[idx] for t in tr_t]
                    slc[6] = apply_line_subset_dropout(slc[6])
                    xr, cdb = agg_raw(slc)
                    ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]
                    xr = xr + 0.10 * torch.randn_like(xr)
                    if rng.random() < 0.40:
                        lam = float(rng.beta(0.4, 0.4))
                        j_g = knn_idx[idx, rng.integers(0, 20, size=len(idx))]
                        slc2 = [t[j_g] for t in tr_t]
                        slc2[6] = apply_line_subset_dropout(slc2[6])
                        xr2, cdb2 = agg_raw(slc2)
                        xr = lam * xr + (1.0 - lam) * xr2
                        cdb = lam * cdb + (1.0 - lam) * cdb2
                        ytb = lam * ytb + (1.0 - lam) * t_yt[j_g]
                        ynb = lam * ynb + (1.0 - lam) * t_yn[j_g]
                        mb = mb * t_m[j_g]
                        wb = lam * wb + (1.0 - lam) * t_w[j_g]
                        yab = lam * yab + (1.0 - lam) * t_ya[j_g]
                    opt.zero_grad(set_to_none=True)
                    out_sc, out_aux = net(xr, cdb)
                    loss = masked_pearson_mse_loss(
                        out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                    ) + 0.20 * torch.mean((out_aux - yab) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                p_va = net(xr_va, cd_va)[0].cpu().numpy()
                p_te = net(xr_te, cd_te)[0].cpu().numpy()
            va_h_seeds.append(row_zscore(p_va.astype(np.float64)))
            te_h_seeds.append(row_zscore(p_te.astype(np.float64)))

        va_h_stack = np.stack(va_h_seeds, axis=0)
        va_h = np.mean(va_h_stack, axis=0)
        var_h = np.mean(np.var(va_h_stack, axis=0), axis=1)
        te_h = np.mean(np.stack(te_h_seeds, axis=0), axis=0)

        te_g_accum += te_g / n_splits
        te_h_accum += te_h / n_splits
        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        sc_g, _ = score_pearson(y_va_true, va_g, meta_va["target_gene"].tolist(), scored_genes)
        sc_h, _ = score_pearson(y_va_true, va_h, meta_va["target_gene"].tolist(), scored_genes)
        sc_gh, _ = score_pearson(
            y_va_true, 0.65 * va_g + 0.35 * va_h, meta_va["target_gene"].tolist(), scored_genes
        )

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_g_list.append(va_g)
        var_g_list.append(var_g)
        oof_h_list.append(va_h)
        var_h_list.append(var_h)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"BioAttn={sc_g:.5f} | BioRaw={sc_h:.5f} | 65/35={sc_gh:.5f}"
        )

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_g = np.vstack(oof_g_list)[order]
    var_g = np.concatenate(var_g_list)[order]
    oof_h = np.vstack(oof_h_list)[order]
    var_h = np.concatenate(var_h_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    tg_oof = meta_oof["target_gene"].tolist()

    sc_g_all, pe_g = score_pearson(y_oof_true, oof_g, tg_oof, scored_genes)
    sc_h_all, pe_h = score_pearson(y_oof_true, oof_h, tg_oof, scored_genes)
    sc_gh_all, _ = score_pearson(y_oof_true, 0.65 * oof_g + 0.35 * oof_h, tg_oof, scored_genes)

    per_line_g = {
        ln: float(np.mean(pe_g[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }
    per_line_h = {
        ln: float(np.mean(pe_h[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }

    print(f"\n=== Steps 17-18 BioAug 10-Fold OOF Complete ({time.time() - t0:.1f}s) ===")
    print(f"Model G (BioAug CrossLineAttn, 100 nets): {sc_g_all:.5f} | {per_line_g}")
    print(f"Model H (BioAug Raw-6546, 60 nets):       {sc_h_all:.5f} | {per_line_h}")
    print(f"65/35 Blend (G + H):                      {sc_gh_all:.5f}")

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step17_gpu_bioaug_crossline_attn_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_g.astype(np.float32), pred_var=var_g.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    np.savez_compressed(
        out_dir / "step18_gpu_bioaug_raw6546_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_h.astype(np.float32), pred_var=var_h.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_bioaug.json").write_text(
        json.dumps(
            {
                "model_g_bioaug_attn": {"mean_pearson": sc_g_all, "per_line": per_line_g},
                "model_h_bioaug_raw": {"mean_pearson": sc_h_all, "per_line": per_line_h},
                "blend_65_35": sc_gh_all,
            },
            indent=2,
        )
    )
    for fname, te_mat in [
        ("SUB-025_step17_gpu_bioaug_crossline_attn.csv", te_g_accum),
        ("SUB-026_step18_gpu_bioaug_raw6546.csv", te_h_accum),
    ]:
        sub_df = pd.concat(
            [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_mat, columns=scored_genes)],
            axis=1,
        )
        sub_df.to_csv(out_dir / fname, index=False)
        print(f"Saved {out_dir / fname} ({sub_df.shape})")


if __name__ == "__main__":
    main()

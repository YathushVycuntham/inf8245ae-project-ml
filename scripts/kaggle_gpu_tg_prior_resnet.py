"""Kaggle T4 GPU Trainer — Target-Gene Prior PureAuxResNet Ensembles (Steps 13 & 14).

Upgrades Steps 11 & 12 by injecting our verified zero-leakage column-side regulatory
prior (``tg_prior_71``: 64-dim gene-readout SVD ``V_gene[target_gene]`` + 6-line
z-scored ``baseline_expression`` profile + measured flag) strictly inside each fold:
  - Model C (Step 13, 10 folds x 8 seeds = 80 nets):
      SVD-160 + sk500 + tg_71 + 21 cond (752 dims), skip=none, d=1 h=640,
      in_drop=0.45, hidden_drop=0.15, wd=0.07, aux_256(0.20), Mixup(0.4), noise(0.10).
  - Model D (Step 14, 10 folds x 5 seeds = 50 nets):
      Raw-6546 + tg_71 + 21 cond (6,638 dims), skip=none, d=1 h=768,
      in_drop=0.55, hidden_drop=0.15, wd=0.08, aux_256(0.20), Mixup(0.4), noise(0.10).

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


class PureAuxResNet(nn.Module):
    """Shallow-wide FiLM bottleneck ResNet (skip=none) with auxiliary target-SVD head."""

    def __init__(
        self,
        in_dim: int,
        cond_dim: int,
        n_scored: int,
        aux_dim: int = 256,
        hidden_dim: int = 640,
        bottleneck_dim: int = 320,
        dropout: float = 0.15,
        in_dropout: float = 0.45,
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


def fit_tg_emb(
    x_imp: np.ndarray,
    line_rows: dict[str, list[int]],
    baseline_log: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tg_rank: int = 64,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Fit column-side gene readout SVD + 6-line baseline prior inside training fold."""
    x_norm = np.zeros_like(x_imp)
    for rows in line_rows.values():
        if rows:
            x_norm[rows] = soft_row_norm(x_imp[rows], 0.5)
    _, s, vt = randomized_svd(
        x_norm - x_norm.mean(axis=0, keepdims=True),
        n_components=tg_rank,
        random_state=seed,
    )
    v_gene = vt.T * np.sqrt(np.maximum(s, 1e-8))[None, :]
    v_gene = v_gene / np.maximum(np.linalg.norm(v_gene, axis=1, keepdims=True), 1e-8)
    v_gene = (v_gene - v_gene.mean(axis=0, keepdims=True)) / np.maximum(
        v_gene.std(axis=0, keepdims=True), 1e-6
    )

    b_mat = np.column_stack([baseline_log[ln] for ln in ALL_LINES])
    b_mat = (b_mat - b_mat.mean(axis=0, keepdims=True)) / np.maximum(
        b_mat.std(axis=0, keepdims=True), 1e-6
    )

    return {
        g: np.concatenate([v_gene[col_idx], b_mat[col_idx], [1.0]])
        for g, col_idx in gene_to_col.items()
    }


def build_tg_mat(meta_q: pd.DataFrame, tg_emb: dict[str, np.ndarray], dim: int = 71) -> np.ndarray:
    out = np.zeros((len(meta_q), dim), dtype=np.float64)
    for i, g in enumerate(meta_q["target_gene"]):
        v = tg_emb.get(str(g))
        if v is not None:
            out[i] = v
    return out


def build_agg_and_cond(
    meta_q: pd.DataFrame,
    by_gene: dict[str, list[tuple[int, str, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    line_mean_unit: dict[str, np.ndarray],
    gene_to_col: dict[str, int],
    tau_src: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_q = len(meta_q)
    n_f = x_imp.shape[1]
    x_agg = np.zeros((n_q, n_f), dtype=np.float64)
    has_src = np.zeros(n_q, dtype=bool)
    cond = np.zeros((n_q, 21), dtype=np.float64)

    sc_set = set(SCORED_LINES)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    for i, (tl, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        tl_s, g_s = str(tl), str(g)
        if tl_s in a2i:
            cond[i, a2i[tl_s]] = 1.0
        num = np.zeros(n_f, dtype=np.float64)
        den = 0.0
        srcs: list[str] = []
        for r_i, sl, nc in by_gene.get(g_s, ()):
            if sl == tl_s:
                continue
            rel = nc / (nc + tau_src)
            w = (0.85 if sl not in sc_set else 1.0) * rel
            vn = x_imp[r_i] / line_rms[sl]
            num += w * vn
            den += w
            srcs.append(sl)
            slot = a2i[sl]
            cond[i, 6 + slot] = rel
            cond[i, 12 + slot] = float(np.dot(vn, line_mean_unit[sl])) / 10.0
        if den > 0.0:
            x_agg[i] = num / den
            has_src[i] = True
        gc = gene_to_col.get(g_s)
        if gc is not None and tl_s in baseline_log:
            bt = float(baseline_log[tl_s][gc])
            bs = float(np.mean([baseline_log[s][gc] for s in srcs])) if srcs else bt
            cond[i, 18] = bt / 5.0
            cond[i, 19] = bs / 5.0
            cond[i, 20] = float(np.clip(bt / max(bs, 0.05), 0.0, 3.0) / 3.0)

    return x_agg, x_agg[:, scored_col_idx], cond, has_src


def train_ensemble_fold(
    x_tr: np.ndarray,
    cd_tr: np.ndarray,
    yt_tr: np.ndarray,
    yn_tr: np.ndarray,
    mask_tr: np.ndarray,
    w_tr: np.ndarray,
    yaux_tr: np.ndarray,
    x_va: np.ndarray,
    cd_va: np.ndarray,
    x_te: np.ndarray,
    cd_te: np.ndarray,
    device: torch.device,
    hidden_dim: int,
    in_dropout: float,
    dropout: float,
    weight_decay: float,
    lr: float,
    n_seeds: int,
    epochs: int,
    base_seed: int,
    noise_std: float = 0.10,
    mixup_p: float = 0.40,
    aux_weight: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_x = torch.from_numpy(x_tr).to(device)
    t_cd = torch.from_numpy(cd_tr).to(device)
    t_yt = torch.from_numpy(yt_tr).to(device)
    t_yn = torch.from_numpy(yn_tr).to(device)
    t_m = torch.from_numpy(mask_tr).to(device)
    t_w = torch.from_numpy(w_tr).to(device)
    t_ya = torch.from_numpy(yaux_tr).to(device)

    t_xva = torch.from_numpy(x_va).to(device)
    t_cva = torch.from_numpy(cd_va).to(device)
    t_xte = torch.from_numpy(x_te).to(device)
    t_cte = torch.from_numpy(cd_te).to(device)

    n_rows = len(x_tr)
    batch_size = 256
    va_seeds = []
    te_seeds = []

    for s_idx in range(n_seeds):
        seed = base_seed + s_idx * 101
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        net = PureAuxResNet(
            in_dim=x_tr.shape[1],
            cond_dim=cd_tr.shape[1],
            n_scored=yt_tr.shape[1],
            aux_dim=yaux_tr.shape[1],
            hidden_dim=hidden_dim,
            bottleneck_dim=hidden_dim // 2,
            dropout=dropout,
            in_dropout=in_dropout,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        net.train()
        for _ in range(epochs):
            perm = rng.permutation(n_rows)
            for st in range(0, n_rows, batch_size):
                idx = perm[st : st + batch_size]
                xb, cdb, ytb, ynb = t_x[idx], t_cd[idx], t_yt[idx], t_yn[idx]
                mb, wb, yab = t_m[idx], t_w[idx], t_ya[idx]
                if noise_std > 0.0:
                    xb = xb + noise_std * torch.randn_like(xb)
                if mixup_p > 0.0 and rng.random() < mixup_p:
                    j_idx = rng.permutation(len(idx))
                    lam = float(rng.beta(0.4, 0.4))
                    xb = lam * xb + (1.0 - lam) * xb[j_idx]
                    cdb = lam * cdb + (1.0 - lam) * cdb[j_idx]
                    ytb = lam * ytb + (1.0 - lam) * ytb[j_idx]
                    ynb = lam * ynb + (1.0 - lam) * ynb[j_idx]
                    mb = mb * mb[j_idx]
                    wb = lam * wb + (1.0 - lam) * wb[j_idx]
                    yab = lam * yab + (1.0 - lam) * yab[j_idx]
                opt.zero_grad(set_to_none=True)
                out_sc, out_aux = net(xb, cdb)
                loss = masked_pearson_mse_loss(
                    out_sc, ytb, ynb, mb, wb, mse_weight=0.10
                ) + aux_weight * torch.mean((out_aux - yab) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            p_va = net(t_xva, t_cva)[0].cpu().numpy().astype(np.float64)
            p_te = net(t_xte, t_cte)[0].cpu().numpy().astype(np.float64)
        va_seeds.append(row_zscore(p_va))
        te_seeds.append(row_zscore(p_te))

    va_stack = np.stack(va_seeds, axis=0)
    va_mean = np.mean(va_stack, axis=0)
    va_var = np.mean(np.var(va_stack, axis=0), axis=1)
    te_mean = np.mean(np.stack(te_seeds, axis=0), axis=0)
    return va_mean, va_var, te_mean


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
    line_mean_unit = {}
    for ln in lm_df.index:
        v = np.nan_to_num(lm_df.loc[ln].to_numpy(dtype=np.float64), nan=0.0)
        line_mean_unit[str(ln)] = v / max(float(np.linalg.norm(v)), 1e-8)

    n_splits = 10
    folds = make_cross_line_folds(meta_df, n_splits=n_splits, seed=42)
    query_cols = ["id", "line", "target_gene", "target_symbol"]

    val_idx_list: list[np.ndarray] = []
    fold_id_list: list[np.ndarray] = []
    k_scored_list: list[np.ndarray] = []
    oof_c_list, var_c_list = [], []
    oof_d_list, var_d_list = [], []
    te_c_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)
    te_d_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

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

        tg_emb = fit_tg_emb(x_imp, line_rows, baseline_log, gene_to_col, tg_rank=64, seed=42)

        tr_agg, sk_tr, cd_tr, has_tr = build_agg_and_cond(
            meta_tr, by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )
        va_agg, sk_va, cd_va, _ = build_agg_and_cond(
            meta_va, by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )
        te_agg, sk_te, cd_te, _ = build_agg_and_cond(
            test_df[query_cols], by_gene, x_imp, line_rms, scored_col_idx,
            baseline_log, line_mean_unit, gene_to_col,
        )

        x_use = tr_agg[has_tr]
        sk_use = sk_tr[has_tr]
        cd_use = cd_tr[has_tr].astype(np.float32)
        meta_use = meta_tr.loc[has_tr].reset_index(drop=True)
        y_raw = x_tr[has_tr][:, scored_col_idx].astype(np.float64)

        tg_tr = build_tg_mat(meta_use, tg_emb, dim=71)
        tg_va = build_tg_mat(meta_va, tg_emb, dim=71)
        tg_te = build_tg_mat(test_df[query_cols], tg_emb, dim=71)

        xm = np.mean(x_use, axis=0, keepdims=True)
        xc = x_use - xm
        xvc = va_agg - xm
        xtc = te_agg - xm

        # SVD-160 + sk500 + tg_71 input for Model C (Step 13)
        u_in, s_in, vt_in = randomized_svd(xc, n_components=160, random_state=42)
        z_tr = u_in * s_in[None, :]
        z_va = xvc @ vt_in.T
        z_te = xtc @ vt_in.T
        z_std = np.maximum(np.std(z_tr, axis=0, keepdims=True), 1e-6)
        sk_std = np.maximum(np.std(sk_use, axis=0, keepdims=True), 1e-6)

        xc_tr = np.hstack([z_tr / z_std, sk_use / sk_std, tg_tr, cd_use]).astype(np.float32)
        xc_va = np.hstack([z_va / z_std, sk_va / sk_std, tg_va, cd_va]).astype(np.float32)
        xc_te = np.hstack([z_te / z_std, sk_te / sk_std, tg_te, cd_te]).astype(np.float32)

        # Raw-6546 + tg_71 input for Model D (Step 14)
        raw_std = np.maximum(np.std(xc, axis=0, keepdims=True), 1e-6)
        xd_tr = np.hstack([xc / raw_std, tg_tr, cd_use]).astype(np.float32)
        xd_va = np.hstack([xvc / raw_std, tg_va, cd_va]).astype(np.float32)
        xd_te = np.hstack([xtc / raw_std, tg_te, cd_te]).astype(np.float32)

        # Target aux SVD-256 across all 6,546 genes
        y_all_tr = x_imp[has_tr]
        y_all_norm = np.zeros_like(y_all_tr)
        lines_use = meta_use["line"].to_numpy()
        for ln in ALL_LINES:
            ml = lines_use == ln
            if np.any(ml):
                y_all_norm[ml] = soft_row_norm(y_all_tr[ml], 0.5)
        u_y, s_y, _ = randomized_svd(
            y_all_norm - y_all_norm.mean(axis=0, keepdims=True),
            n_components=256,
            random_state=42,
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

        cd_va_f32 = cd_va.astype(np.float32)
        cd_te_f32 = cd_te.astype(np.float32)

        va_c, var_c, te_c = train_ensemble_fold(
            xc_tr, cd_use, yt_f32, yn_f32, mask_arr, sw_f32, yaux_tr,
            xc_va, cd_va_f32, xc_te, cd_te_f32,
            device=device, hidden_dim=640, in_dropout=0.45, dropout=0.15,
            weight_decay=0.07, lr=2e-3, n_seeds=8, epochs=95,
            base_seed=42 + fold_id * 1000,
        )
        va_d, var_d, te_d = train_ensemble_fold(
            xd_tr, cd_use, yt_f32, yn_f32, mask_arr, sw_f32, yaux_tr,
            xd_va, cd_va_f32, xd_te, cd_te_f32,
            device=device, hidden_dim=768, in_dropout=0.55, dropout=0.15,
            weight_decay=0.08, lr=1.5e-3, n_seeds=5, epochs=95,
            base_seed=5042 + fold_id * 1000,
        )

        te_c_accum += te_c / n_splits
        te_d_accum += te_d / n_splits
        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        sc_c, _ = score_pearson(y_va_true, va_c, meta_va["target_gene"].tolist(), scored_genes)
        sc_d, _ = score_pearson(y_va_true, va_d, meta_va["target_gene"].tolist(), scored_genes)
        sc_cd, _ = score_pearson(
            y_va_true, 0.55 * va_c + 0.45 * va_d, meta_va["target_gene"].tolist(), scored_genes
        )

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )

        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_c_list.append(va_c)
        var_c_list.append(var_c)
        oof_d_list.append(va_d)
        var_d_list.append(var_d)
        print(
            f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): "
            f"TG_SVD160={sc_c:.5f} | TG_Raw6546={sc_d:.5f} | 55/45={sc_cd:.5f}"
        )

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof_c = np.vstack(oof_c_list)[order]
    var_c = np.concatenate(var_c_list)[order]
    oof_d = np.vstack(oof_d_list)[order]
    var_d = np.concatenate(var_d_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    tg_oof = meta_oof["target_gene"].tolist()

    sc_c_all, pe_c = score_pearson(y_oof_true, oof_c, tg_oof, scored_genes)
    sc_d_all, pe_d = score_pearson(y_oof_true, oof_d, tg_oof, scored_genes)
    sc_cd_all, _ = score_pearson(y_oof_true, 0.55 * oof_c + 0.45 * oof_d, tg_oof, scored_genes)

    per_line_c = {
        ln: float(np.mean(pe_c[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }
    per_line_d = {
        ln: float(np.mean(pe_d[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }

    print(f"\n=== 10-Fold OOF Complete ({time.time() - t0:.1f}s) ===")
    print(f"Model C (TG-Prior SVD-160, 80 nets):  {sc_c_all:.5f} | {per_line_c}")
    print(f"Model D (TG-Prior Raw-6546, 50 nets): {sc_d_all:.5f} | {per_line_d}")
    print(f"55/45 Blend (C + D):                  {sc_cd_all:.5f}")

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "step13_gpu_tg_svd160_aux_resnet_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_c.astype(np.float32), pred_var=var_c.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    np.savez_compressed(
        out_dir / "step14_gpu_tg_raw6546_aux_resnet_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof_d.astype(np.float32), pred_var=var_d.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_tg_prior_resnet.json").write_text(
        json.dumps(
            {
                "model_c_tg_svd160": {"mean_pearson": sc_c_all, "per_line": per_line_c},
                "model_d_tg_raw6546": {"mean_pearson": sc_d_all, "per_line": per_line_d},
                "blend_55_45": sc_cd_all,
            },
            indent=2,
        )
    )

    for fname, te_mat in [
        ("SUB-018_step13_gpu_tg_svd160_resnet.csv", te_c_accum),
        ("SUB-019_step14_gpu_tg_raw6546_resnet.csv", te_d_accum),
    ]:
        sub_df = pd.concat(
            [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_mat, columns=scored_genes)],
            axis=1,
        )
        sub_df.to_csv(out_dir / fname, index=False)
        print(f"Saved {out_dir / fname} ({sub_df.shape})")


if __name__ == "__main__":
    main()

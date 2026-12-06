"""Kaggle T4 GPU Trainer — Step 16: Cross-Line Attention + Subspace Residual ResNet.

Fills both gaps diagnosed in our residual analysis:
  1. Replaces fixed similarity-collapsed ``x_agg`` weighting with a permutation-invariant
     Target-Conditioned Cross-Attention encoder over each observed source cell line's
     SVD-96 response token + reliability/stress/baseline metadata (``[rel, stress, rms, b]``).
  2. Adds an explicit Subspace ``line_mean_response`` scalar residual head
     (``y_hat = y_base + c_delta * u_line_mean``) with true within-line 40% Mixup.

Trains 10 folds x 10 seeds = 100 networks on T4 GPU, matching
``knockdown.cv.make_cross_line_folds(n_splits=10, seed=42)`` bit-for-bit.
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
    """Fit zero-leakage gene readout SVD + 6-line baseline + per-line token SVD basis."""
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


def extract_features(
    meta_q: pd.DataFrame,
    by_gene: dict[str, list[tuple[int, str, float]]],
    x_imp: np.ndarray,
    line_rms: dict[str, float],
    scored_col_idx: np.ndarray,
    baseline_log: dict[str, np.ndarray],
    b_mat: np.ndarray,
    line_mean_unit: dict[str, np.ndarray],
    u_lm_6546: dict[str, np.ndarray],
    u_lm_500: dict[str, np.ndarray],
    tg_emb: dict[str, np.ndarray],
    vt_tok: np.ndarray,
    gene_to_col: dict[str, int],
    tau_src: float = 30.0,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    n_q = len(meta_q)
    n_f = x_imp.shape[1]
    tok_rank = vt_tok.shape[0]
    x_agg = np.zeros((n_q, n_f), dtype=np.float64)
    has_src = np.zeros(n_q, dtype=bool)
    cond = np.zeros((n_q, 21), dtype=np.float64)
    tg_m = np.zeros((n_q, 71), dtype=np.float64)
    toks = np.zeros((n_q, 6, tok_rank + 4), dtype=np.float64)
    lmask = np.zeros((n_q, 6), dtype=np.float64)
    u_mat = np.zeros((n_q, len(scored_col_idx)), dtype=np.float64)

    sc_set = set(SCORED_LINES)
    a2i = {ln: i for i, ln in enumerate(ALL_LINES)}

    for i, (tl, g) in enumerate(zip(meta_q["line"], meta_q["target_gene"])):
        ts, gs = str(tl), str(g)
        u_mat[i] = u_lm_500[ts]
        cond[i, a2i[ts]] = 1.0
        num = np.zeros(n_f, dtype=np.float64)
        den = 0.0
        srcs: list[str] = []
        gc = gene_to_col.get(gs)
        for r_i, sl, nc in by_gene.get(gs, ()):
            if sl == ts:
                continue
            rel = nc / (nc + tau_src)
            w = (0.85 if sl not in sc_set else 1.0) * rel
            vn = x_imp[r_i] / line_rms[sl]
            num += w * vn
            den += w
            srcs.append(sl)
            s_slot = a2i[sl]
            cond[i, 6 + s_slot] = rel
            cond[i, 12 + s_slot] = float(np.dot(vn, line_mean_unit[sl])) / 10.0
            lmask[i, s_slot] = 1.0
            toks[i, s_slot, :tok_rank] = vn @ vt_tok.T
            toks[i, s_slot, tok_rank] = rel
            toks[i, s_slot, tok_rank + 1] = float(np.dot(vn - vn.mean(), u_lm_6546[sl]))
            toks[i, s_slot, tok_rank + 2] = float(np.sqrt(np.mean(vn ** 2)))
            if gc is not None:
                toks[i, s_slot, tok_rank + 3] = b_mat[gc, s_slot]
        if den > 0.0:
            x_agg[i] = num / den
            has_src[i] = True
        if gc is not None:
            bt = float(baseline_log[ts][gc])
            bs = float(np.mean([baseline_log[s][gc] for s in srcs])) if srcs else bt
            cond[i, 18] = bt / 5.0
            cond[i, 19] = bs / 5.0
            cond[i, 20] = float(np.clip(bt / max(bs, 0.05), 0.0, 3.0) / 3.0)
            v_tg = tg_emb.get(gs)
            if v_tg is not None:
                tg_m[i] = v_tg

    return x_agg, x_agg[:, scored_col_idx], cond, tg_m, toks, lmask, u_mat, has_src


def train_fold_attn(
    tk_tr: np.ndarray,
    lm_tr: np.ndarray,
    xb_tr: np.ndarray,
    tg_tr: np.ndarray,
    cd_tr: np.ndarray,
    u_tr: np.ndarray,
    line_ids_tr: np.ndarray,
    yt_tr: np.ndarray,
    yn_tr: np.ndarray,
    mask_tr: np.ndarray,
    w_tr: np.ndarray,
    yaux_tr: np.ndarray,
    tk_va: np.ndarray,
    lm_va: np.ndarray,
    xb_va: np.ndarray,
    tg_va: np.ndarray,
    cd_va: np.ndarray,
    u_va: np.ndarray,
    tk_te: np.ndarray,
    lm_te: np.ndarray,
    xb_te: np.ndarray,
    tg_te: np.ndarray,
    cd_te: np.ndarray,
    u_te: np.ndarray,
    device: torch.device,
    n_seeds: int = 10,
    epochs: int = 95,
    base_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_tk = torch.from_numpy(tk_tr).to(device)
    t_lm = torch.from_numpy(lm_tr).to(device)
    t_xb = torch.from_numpy(xb_tr).to(device)
    t_tg = torch.from_numpy(tg_tr).to(device)
    t_cd = torch.from_numpy(cd_tr).to(device)
    t_u = torch.from_numpy(u_tr).to(device)
    t_yt = torch.from_numpy(yt_tr).to(device)
    t_yn = torch.from_numpy(yn_tr).to(device)
    t_m = torch.from_numpy(mask_tr).to(device)
    t_w = torch.from_numpy(w_tr).to(device)
    t_ya = torch.from_numpy(yaux_tr).to(device)

    va_tensors = [torch.from_numpy(a).to(device) for a in (tk_va, lm_va, xb_va, tg_va, cd_va, u_va)]
    te_tensors = [torch.from_numpy(a).to(device) for a in (tk_te, lm_te, xb_te, tg_te, cd_te, u_te)]

    n_rows = len(xb_tr)
    batch_size = 256
    va_seeds, te_seeds = [], []

    for s_idx in range(n_seeds):
        seed = base_seed + s_idx * 101
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        rng = np.random.default_rng(seed)

        net = CrossLineAttnSubspaceResNet(
            line_feat_dim=tk_tr.shape[2],
            base_in_dim=xb_tr.shape[1],
            cond_dim=cd_tr.shape[1],
            n_scored=yt_tr.shape[1],
            aux_dim=yaux_tr.shape[1],
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.07)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        net.train()
        for _ in range(epochs):
            perm = rng.permutation(n_rows)
            for st in range(0, n_rows, batch_size):
                idx = perm[st : st + batch_size]
                tkb, lmb, xb = t_tk[idx], t_lm[idx], t_xb[idx]
                tgb, cdb, ub = t_tg[idx], t_cd[idx], t_u[idx]
                ytb, ynb, mb, wb, yab = t_yt[idx], t_yn[idx], t_m[idx], t_w[idx], t_ya[idx]
                xb = xb + 0.10 * torch.randn_like(xb)
                if rng.random() < 0.40:
                    lid_b = line_ids_tr[idx]
                    j_rel = np.arange(len(idx))
                    for lv in range(6):
                        pos = np.where(lid_b == lv)[0]
                        if len(pos) > 1:
                            j_rel[pos] = rng.permutation(pos)
                    j_t = torch.as_tensor(j_rel, device=device, dtype=torch.long)
                    lam = float(rng.beta(0.4, 0.4))
                    xb = lam * xb + (1.0 - lam) * xb[j_t]
                    cdb = lam * cdb + (1.0 - lam) * cdb[j_t]
                    tkb = lam * tkb + (1.0 - lam) * tkb[j_t]
                    lmb = torch.maximum(lmb, lmb[j_t])
                    tgb = lam * tgb + (1.0 - lam) * tgb[j_t]
                    ytb = lam * ytb + (1.0 - lam) * ytb[j_t]
                    ynb = lam * ynb + (1.0 - lam) * ynb[j_t]
                    mb = mb * mb[j_t]
                    wb = lam * wb + (1.0 - lam) * wb[j_t]
                    yab = lam * yab + (1.0 - lam) * yab[j_t]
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
            p_va = net(*va_tensors)[0].cpu().numpy().astype(np.float64)
            p_te = net(*te_tensors)[0].cpu().numpy().astype(np.float64)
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
    oof_list, var_list = [], []
    te_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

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

        tg_emb, b_mat, vt_tok = fit_tg_and_tok_basis(
            x_imp, line_rows, baseline_log, gene_to_col, tg_rank=64, tok_rank=96, seed=42
        )

        tr_agg, sk_tr, cd_tr, tg_tr, tk_tr, lm_tr, u_tr, has_tr = extract_features(
            meta_tr, by_gene, x_imp, line_rms, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, vt_tok, gene_to_col,
        )
        va_agg, sk_va, cd_va, tg_va, tk_va, lm_va, u_va, _ = extract_features(
            meta_va, by_gene, x_imp, line_rms, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, vt_tok, gene_to_col,
        )
        te_agg, sk_te, cd_te, tg_te, tk_te, lm_te, u_te, _ = extract_features(
            test_df[query_cols], by_gene, x_imp, line_rms, scored_col_idx, baseline_log, b_mat,
            line_mean_unit, u_lm_6546, u_lm_500, tg_emb, vt_tok, gene_to_col,
        )

        x_use = tr_agg[has_tr]
        sk_use = sk_tr[has_tr]
        cd_use = cd_tr[has_tr].astype(np.float32)
        tg_use = tg_tr[has_tr].astype(np.float32)
        tk_use = tk_tr[has_tr]
        lm_use = lm_tr[has_tr].astype(np.float32)
        u_use = u_tr[has_tr].astype(np.float32)
        meta_use = meta_tr.loc[has_tr].reset_index(drop=True)
        y_raw = x_tr[has_tr][:, scored_col_idx].astype(np.float64)

        xm = np.mean(x_use, axis=0, keepdims=True)
        xc = x_use - xm
        u_in, s_in, vt_in = randomized_svd(xc, n_components=160, random_state=42)
        z_tr = u_in * s_in[None, :]
        z_va = (va_agg - xm) @ vt_in.T
        z_te = (te_agg - xm) @ vt_in.T
        z_std = np.maximum(np.std(z_tr, axis=0, keepdims=True), 1e-6)
        sk_std = np.maximum(np.std(sk_use, axis=0, keepdims=True), 1e-6)
        tk_std = np.maximum(np.std(tk_use, axis=(0, 1), keepdims=True), 1e-6)

        xb_tr = np.hstack([z_tr / z_std, sk_use / sk_std, tg_use, cd_use]).astype(np.float32)
        xb_va = np.hstack([z_va / z_std, sk_va / sk_std, tg_va, cd_va]).astype(np.float32)
        xb_te = np.hstack([z_te / z_std, sk_te / sk_std, tg_te, cd_te]).astype(np.float32)

        tk_tr_s = (tk_use / tk_std).astype(np.float32)
        tk_va_s = (tk_va / tk_std).astype(np.float32)
        tk_te_s = (tk_te / tk_std).astype(np.float32)

        y_all_tr = x_imp[has_tr]
        y_all_norm = np.zeros_like(y_all_tr)
        lines_use = meta_use["line"].to_numpy()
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
        line_ids_tr = np.array([a2i[str(ln)] for ln in lines_use], dtype=np.int64)

        va_p, var_p, te_p = train_fold_attn(
            tk_tr_s, lm_use, xb_tr, tg_use, cd_use, u_use, line_ids_tr,
            yt_f32, yn_f32, mask_arr, sw_f32, yaux_tr,
            tk_va_s, lm_va.astype(np.float32), xb_va, tg_va.astype(np.float32),
            cd_va.astype(np.float32), u_va.astype(np.float32),
            tk_te_s, lm_te.astype(np.float32), xb_te, tg_te.astype(np.float32),
            cd_te.astype(np.float32), u_te.astype(np.float32),
            device=device, n_seeds=10, epochs=95, base_seed=42 + fold_id * 1000,
        )

        te_accum += te_p / n_splits
        y_va_true = x_all[va_idx][:, scored_col_idx].astype(np.float64)
        sc_f, _ = score_pearson(y_va_true, va_p, meta_va["target_gene"].tolist(), scored_genes)

        tr_sc = meta_tr.loc[~meta_tr["extra_line"]]
        tr_sc_cnts = tr_sc.groupby("target_gene")["line"].nunique().to_dict()
        k_sc_va = np.array(
            [int(tr_sc_cnts.get(g, 0)) for g in meta_va["target_gene"]], dtype=np.int64
        )
        val_idx_list.append(va_idx)
        fold_id_list.append(np.full(len(va_idx), fold_id, dtype=np.int64))
        k_scored_list.append(k_sc_va)
        oof_list.append(va_p)
        var_list.append(var_p)
        print(f"Fold {fold_id:02d} ({time.time() - tf:.1f}s): AttnSubspace={sc_f:.5f}")

    all_val_idx = np.concatenate(val_idx_list)
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_fold_ids = np.concatenate(fold_id_list)[order]
    all_k_scored = np.concatenate(k_scored_list)[order]
    oof = np.vstack(oof_list)[order]
    var = np.concatenate(var_list)[order]

    y_oof_true = x_all[all_val_idx][:, scored_col_idx].astype(np.float64)
    meta_oof = meta_df.iloc[all_val_idx].reset_index(drop=True)
    sc_all, pe_all = score_pearson(
        y_oof_true, oof, meta_oof["target_gene"].tolist(), scored_genes
    )
    per_line = {
        ln: float(np.mean(pe_all[meta_oof["line"].to_numpy() == ln])) for ln in SCORED_LINES
    }

    print(f"\n=== Step 16 CrossLineAttnSubspace 10-Fold OOF Complete ({time.time() - t0:.1f}s) ===")
    print(f"OOF Mean Pearson (100 nets): {sc_all:.5f} | {per_line}")

    kaggle_work = Path("/kaggle/working")
    out_dir = kaggle_work if kaggle_work.exists() else Path("experiments/oof")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "step16_gpu_crossline_attn_subspace_source_only_cross_line_10fold.npz",
        val_idx=all_val_idx, preds=oof.astype(np.float32), pred_var=var.astype(np.float32),
        fold_ids=all_fold_ids, k_scored=all_k_scored,
    )
    (out_dir / "metrics_gpu_attn_subspace.json").write_text(
        json.dumps({"mean_pearson": sc_all, "per_line": per_line}, indent=2)
    )
    sub_df = pd.concat(
        [test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_accum, columns=scored_genes)],
        axis=1,
    )
    sub_df.to_csv(out_dir / "SUB-021_step16_gpu_crossline_attn_subspace.csv", index=False)
    print(f"Saved {out_dir / 'SUB-021_step16_gpu_crossline_attn_subspace.csv'} ({sub_df.shape})")


if __name__ == "__main__":
    main()

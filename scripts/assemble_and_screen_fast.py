"""Low-RAM (<200 MB) 10-Fold Checkpoint Assembler & Fast Stage-1/2 Screener.

Reads ONLY metadata + the 500 scored columns from ``train.parquet`` in float32 (~17 MB)
so local evaluation never spikes memory.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORED_LINES = ("K562", "RPE1", "Jurkat", "HepG2")
META_COLS = ("id", "line", "target_gene", "target_symbol", "n_cells", "fold", "extra_line")


def row_zscore(mat: np.ndarray) -> np.ndarray:
    m = mat.astype(np.float64, copy=False)
    mu = m.mean(axis=1, keepdims=True)
    xc = m - mu
    sd = np.sqrt(np.mean(xc * xc, axis=1, keepdims=True))
    return np.where(sd > 1e-8, xc / np.maximum(sd, 1e-8), 0.0)


def load_scored_ground_truth(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray, list[str], pd.DataFrame]:
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", nrows=1)
    scored_genes = [c for c in sample_sub.columns if c != "id"]
    train_df = pd.read_parquet(data_dir / "train.parquet", columns=list(META_COLS) + scored_genes)
    meta = train_df[list(META_COLS)].reset_index(drop=True)
    y_500 = train_df[scored_genes].to_numpy(dtype=np.float32)
    del train_df
    gc.collect()
    test_df = pd.read_csv(data_dir / "test.csv", usecols=["id", "line", "target_gene", "target_symbol"])
    return meta, y_500, scored_genes, test_df


def score_pearson_fast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_genes: list[str],
    scored_genes: list[str],
) -> tuple[float, np.ndarray]:
    g2p = {g: i for i, g in enumerate(scored_genes)}
    scores = np.empty(len(target_genes), dtype=np.float64)
    for i, g in enumerate(target_genes):
        yt = y_true[i].astype(np.float64, copy=False)
        yp = y_pred[i].astype(np.float64, copy=False)
        m = ~np.isnan(yt)
        pos = g2p.get(str(g))
        if pos is not None:
            m[pos] = False
        tv, pv = yt[m], yp[m]
        tc, pc = tv - tv.mean(), pv - pv.mean()
        d = float(np.linalg.norm(tc) * np.linalg.norm(pc))
        scores[i] = float(np.dot(tc, pc) / d) if d > 1e-12 else 0.0
    return float(scores.mean()), scores


def assemble_checkpoints(
    ckpt_dir: Path,
    oof_out: Path,
    sub_out: Path,
    data_dir: Path,
) -> None:
    meta, y_500, scored_genes, test_df = load_scored_ground_truth(data_dir)
    vi_l, fi_l, ks_l, oof_l, var_l = [], [], [], [], []
    te_accum = np.zeros((len(test_df), len(scored_genes)), dtype=np.float64)

    for f in range(10):
        p = ckpt_dir / f"fold_{f:02d}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing fold checkpoint: {p}")
        ck = np.load(p)
        vi_l.append(ck["val_idx"])
        fi_l.append(ck["fold_ids"])
        ks_l.append(ck["k_scored"])
        oof_l.append(ck["va_ens"].astype(np.float32))
        var_l.append(ck["var_va"].astype(np.float32))
        te_accum += ck["te_fold"].astype(np.float64) / 10.0

    all_vi = np.concatenate(vi_l)
    order = np.argsort(all_vi)
    all_vi = all_vi[order]
    all_fi = np.concatenate(fi_l)[order]
    all_ks = np.concatenate(ks_l)[order]
    oof_all = np.vstack(oof_l)[order]
    var_all = np.concatenate(var_l)[order]

    y_oof = y_500[all_vi]
    meta_oof = meta.iloc[all_vi].reset_index(drop=True)
    sc, pe = score_pearson_fast(y_oof, oof_all, meta_oof["target_gene"].tolist(), scored_genes)
    per_line = {ln: round(float(pe[meta_oof["line"].to_numpy() == ln].mean()), 5) for ln in SCORED_LINES}

    oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        oof_out,
        val_idx=all_vi,
        preds=oof_all.astype(np.float32),
        pred_var=var_all.astype(np.float32),
        fold_ids=all_fi,
        k_scored=all_ks,
    )
    te_final = row_zscore(te_accum).astype(np.float32)
    sub_out.parent.mkdir(parents=True, exist_ok=True)
    sub_df = pd.concat([test_df[["id"]].reset_index(drop=True), pd.DataFrame(te_final, columns=scored_genes)], axis=1)
    sub_df.to_csv(sub_out, index=False)

    print(f"Assembled {oof_out.name}: OOF={sc:.5f} | per_line={per_line}", flush=True)
    print(f"Saved submission: {sub_out} {sub_df.shape}", flush=True)
    del sub_df, te_final, te_accum
    gc.collect()

    # Quick correlation & diversity check against SUB-068
    sub68_path = Path("experiments/oof/SUB-068_zero_param_5050_master_v45_plus_sub064_oof.npz")
    if sub68_path.exists():
        d68 = np.load(sub68_path)
        m68 = {int(v): i for i, v in enumerate(d68["val_idx"])}
        p68 = row_zscore(np.vstack([d68["preds"][m68[int(v)]] for v in all_vi]))
        pnew = row_zscore(oof_all)
        af = p68.ravel().astype(np.float64)
        bf = pnew.ravel().astype(np.float64)
        ac, bc = af - af.mean(), bf - bf.mean()
        corr = float(np.dot(ac, bc) / max(np.linalg.norm(ac) * np.linalg.norm(bc), 1e-12))
        s68, _ = score_pearson_fast(y_oof, p68, meta_oof["target_gene"].tolist(), scored_genes)
        print(f"vs SUB-068 ({s68:.5f}): corr={corr:.4f}")
        for a in (0.03, 0.06, 0.10):
            sb, _ = score_pearson_fast(y_oof, row_zscore((1.0 - a) * p68 + a * pnew), meta_oof["target_gene"].tolist(), scored_genes)
            print(f"  direct blend a={a:.2f}: {sb:.5f} ({sb - s68:+.5f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--oof-out", required=True)
    ap.add_argument("--sub-out", required=True)
    ap.add_argument("--data-dir", default="data/raw/inf8245ae-knockdown-responses")
    args = ap.parse_args()
    assemble_checkpoints(Path(args.ckpt_dir), Path(args.oof_out), Path(args.sub_out), Path(args.data_dir))


if __name__ == "__main__":
    main()

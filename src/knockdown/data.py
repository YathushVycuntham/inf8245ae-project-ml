"""Data loading helpers for the INF8245AE Perturb-seq competition."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from knockdown.paths import get_data_dir

META_COLS: tuple[str, ...] = (
    "id",
    "line",
    "target_gene",
    "target_symbol",
    "n_cells",
    "fold",
    "extra_line",
)
SCORED_LINES: tuple[str, ...] = ("K562", "RPE1", "Jurkat", "HepG2")
EXTRA_LINES: tuple[str, ...] = ("HCT116", "HEK293T")


def load_genes(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load genes.csv mapping Ensembl gene_id -> symbol and scored flag."""
    return pd.read_csv(get_data_dir(data_dir) / "genes.csv")


def get_scored_genes(data_dir: str | Path | None = None) -> list[str]:
    """Return the 500 scored Ensembl gene IDs in exact submission column order."""
    sub_head = pd.read_csv(get_data_dir(data_dir) / "sample_submission.csv", nrows=0)
    return [c for c in sub_head.columns if c != "id"]


def load_train(
    data_dir: str | Path | None = None,
    include_extra_lines: bool = True,
    scored_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train.parquet split into ``(meta_df, response_df)``.

    Parameters
    ----------
    data_dir:
        Optional override for the raw competition directory.
    include_extra_lines:
        If False, filter out ``extra_line == True`` rows (HCT116, HEK293T).
    scored_only:
        If True, restrict ``response_df`` columns to the 500 scored genes in
        submission column order.
    """
    resolved = get_data_dir(data_dir)
    if scored_only:
        gene_cols = get_scored_genes(resolved)
        cols = [*META_COLS, *gene_cols]
        df = pd.read_parquet(resolved / "train.parquet", columns=cols)
    else:
        df = pd.read_parquet(resolved / "train.parquet")
        gene_cols = [c for c in df.columns if c not in META_COLS]

    if not include_extra_lines:
        df = df.loc[~df["extra_line"]].reset_index(drop=True)

    meta_df = df[list(META_COLS)].copy()
    response_df = df[gene_cols].copy()
    return meta_df, response_df


def load_test(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load test.csv entries to predict."""
    return pd.read_csv(get_data_dir(data_dir) / "test.csv")


def load_baseline_expression(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load baseline_expression.csv (per-line unperturbed CP10K control profiles)."""
    return pd.read_csv(get_data_dir(data_dir) / "baseline_expression.csv")


def load_line_mean_response(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load line_mean_response.csv (per-line averages subtracted from responses)."""
    return pd.read_csv(get_data_dir(data_dir) / "line_mean_response.csv")

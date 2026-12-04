"""Submission validation and saving utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from knockdown.paths import get_data_dir


def validate_submission(
    submission: str | Path | pd.DataFrame,
    data_dir: str | Path | None = None,
) -> dict[str, object]:
    """Validate submission schema, ID order, finiteness, and constant-row pitfalls.

    Raises ``ValueError`` on structural or NaN/Inf errors. Returns a summary dict
    including ``n_rows``, ``n_cols``, and ``n_constant_rows``.
    """
    resolved_dir = get_data_dir(data_dir)
    sample = pd.read_csv(resolved_dir / "sample_submission.csv")

    if isinstance(submission, (str, Path)):
        sub_df = pd.read_csv(submission)
    else:
        sub_df = submission

    if list(sub_df.columns) != list(sample.columns):
        raise ValueError(
            f"Column mismatch: expected {len(sample.columns)} columns matching "
            f"sample_submission.csv, got {len(sub_df.columns)}."
        )

    if len(sub_df) != len(sample):
        raise ValueError(
            f"Row count mismatch: expected {len(sample)} rows, got {len(sub_df)}."
        )

    if not sub_df["id"].equals(sample["id"]):
        raise ValueError("Submission 'id' column does not match sample_submission.csv order.")

    gene_cols = list(sample.columns[1:])
    values = sub_df[gene_cols].to_numpy(dtype=np.float64, copy=False)

    if not np.all(np.isfinite(values)):
        n_bad = int(np.sum(~np.isfinite(values)))
        raise ValueError(f"Submission contains {n_bad} NaN or infinite entries.")

    row_stds = np.std(values, axis=1)
    n_constant = int(np.sum(row_stds <= 1e-12))

    return {
        "n_rows": len(sub_df),
        "n_cols": len(sub_df.columns),
        "n_constant_rows": n_constant,
        "mean_abs": float(np.mean(np.abs(values))),
        "std_global": float(np.std(values)),
    }


def save_submission(
    preds_df: pd.DataFrame,
    out_path: str | Path,
    data_dir: str | Path | None = None,
    validate: bool = True,
) -> Path:
    """Write a submission DataFrame to CSV after optional schema validation."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if validate:
        validate_submission(preds_df, data_dir=data_dir)
    preds_df.to_csv(out, index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a Kaggle submission CSV.")
    parser.add_argument("submission_csv", type=Path, help="Path to submission CSV.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override raw data dir.")
    args = parser.parse_args()

    report = validate_submission(args.submission_csv, data_dir=args.data_dir)
    print(f"VALID: {args.submission_csv}")
    for key, val in report.items():
        print(f"  {key}: {val}")
    if report["n_constant_rows"]:
        print(
            f"WARNING: {report['n_constant_rows']} rows have near-zero variance "
            "and will score 0 Pearson correlation."
        )


if __name__ == "__main__":
    main()

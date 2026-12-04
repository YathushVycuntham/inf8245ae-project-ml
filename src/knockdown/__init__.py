"""Shared utilities for the INF8245AE Perturb-seq knockdown response project."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from knockdown.data import (
    EXTRA_LINES,
    META_COLS,
    SCORED_LINES,
    get_scored_genes,
    load_baseline_expression,
    load_genes,
    load_line_mean_response,
    load_test,
    load_train,
)
from knockdown.metrics import pearson_entry, score_predictions
from knockdown.paths import (
    get_data_dir,
    get_processed_dir,
    get_project_root,
    get_submissions_dir,
    is_kaggle,
)

if TYPE_CHECKING:
    from knockdown.submission import save_submission, validate_submission

__all__ = [
    "EXTRA_LINES",
    "META_COLS",
    "SCORED_LINES",
    "get_data_dir",
    "get_processed_dir",
    "get_project_root",
    "get_scored_genes",
    "get_submissions_dir",
    "is_kaggle",
    "load_baseline_expression",
    "load_genes",
    "load_line_mean_response",
    "load_test",
    "load_train",
    "pearson_entry",
    "save_submission",
    "score_predictions",
    "validate_submission",
]


def __getattr__(name: str) -> Any:
    if name in ("save_submission", "validate_submission"):
        from knockdown import submission

        return getattr(submission, name)
    raise AttributeError(f"module 'knockdown' has no attribute {name!r}")

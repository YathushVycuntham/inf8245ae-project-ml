"""Leak-free CV runner, OOF artifact saver, and registry logger."""

from __future__ import annotations

import csv
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from knockdown.cv import SplitResult, compute_k_scored_sources, evaluate_oof, iter_splits
from knockdown.data import (
    get_scored_genes,
    load_baseline_expression,
    load_genes,
    load_line_mean_response,
    load_test,
    load_train,
)
from knockdown.models.base import ModelContext, PerturbModel
from knockdown.paths import get_project_root, get_submissions_dir
from knockdown.submission import save_submission


@dataclass(frozen=True)
class DataBundle:
    """Loaded competition arrays and metadata shared across CV runs."""

    meta: pd.DataFrame
    x_all: np.ndarray
    context: ModelContext
    test_df: pd.DataFrame


def load_data_bundle(data_dir: str | Path | None = None) -> DataBundle:
    """Load full training matrix (6,546 genes), metadata, and test table."""
    meta_df, resp_df = load_train(data_dir=data_dir, include_extra_lines=True, scored_only=False)
    scored_genes = tuple(get_scored_genes(data_dir=data_dir))
    gene_cols = tuple(resp_df.columns.tolist())
    col_to_idx = {g: i for i, g in enumerate(gene_cols)}
    scored_col_idx = np.array([col_to_idx[g] for g in scored_genes], dtype=np.int64)

    context = ModelContext(
        gene_cols=gene_cols,
        scored_genes=scored_genes,
        scored_col_idx=scored_col_idx,
        baseline_df=load_baseline_expression(data_dir=data_dir),
        line_mean_df=load_line_mean_response(data_dir=data_dir),
        genes_df=load_genes(data_dir=data_dir),
    )
    x_all = resp_df.to_numpy(dtype=np.float32, copy=True)
    test_df = load_test(data_dir=data_dir)
    return DataBundle(meta=meta_df, x_all=x_all, context=context, test_df=test_df)


def run_cv(
    bundle: DataBundle,
    model_factory: Callable[[], PerturbModel],
    scheme: str = "cross_line_5fold",
    include_extra_lines: bool = True,
    seed: int = 42,
    save_oof_dir: Path | None = None,
    exp_tag: str | None = None,
) -> tuple[SplitResult, np.ndarray, np.ndarray]:
    """Run leak-free CV for ``scheme`` and return ``(SplitResult, val_indices, oof_preds)``."""
    val_idx_list: list[np.ndarray] = []
    pred_list: list[np.ndarray] = []
    pred_var_list: list[np.ndarray] = []
    fold_id_list: list[np.ndarray] = []
    k_scored_list: list[np.ndarray] = []

    query_cols = ["id", "line", "target_gene", "target_symbol"]
    scored_idx = bundle.context.scored_col_idx

    for fold_id, train_idx, val_idx in iter_splits(
        bundle.meta,
        scheme=scheme,
        seed=seed,
        include_extra_lines=include_extra_lines,
    ):
        meta_tr = bundle.meta.iloc[train_idx].reset_index(drop=True)
        x_tr = bundle.x_all[train_idx]
        meta_query = bundle.meta.iloc[val_idx][query_cols].reset_index(drop=True)

        model = model_factory()
        model.fit(meta_tr, x_tr, bundle.context)
        preds = model.predict(meta_query)

        val_idx_list.append(val_idx)
        pred_list.append(preds)
        if hasattr(model, "last_pred_var_") and len(model.last_pred_var_) == len(val_idx):
            pred_var_list.append(np.asarray(model.last_pred_var_, dtype=np.float64))
        fold_id_list.append(np.full(len(val_idx), fold_id, dtype=np.int64))
        k_scored_list.append(compute_k_scored_sources(bundle.meta, train_idx, val_idx))

    all_val_idx = np.concatenate(val_idx_list)
    all_preds = np.vstack(pred_list)
    all_fold_ids = np.concatenate(fold_id_list)
    all_k_scored = np.concatenate(k_scored_list)
    all_pred_var = (
        np.concatenate(pred_var_list) if len(pred_var_list) == len(val_idx_list) else None
    )

    # Sort back into original meta index order for clean OOF comparison/stacking.
    order = np.argsort(all_val_idx)
    all_val_idx = all_val_idx[order]
    all_preds = all_preds[order]
    all_fold_ids = all_fold_ids[order]
    all_k_scored = all_k_scored[order]
    if all_pred_var is not None:
        all_pred_var = all_pred_var[order]

    y_true = bundle.x_all[all_val_idx][:, scored_idx].astype(np.float64)
    meta_eval = bundle.meta.iloc[all_val_idx].reset_index(drop=True)

    result = evaluate_oof(
        y_true=y_true,
        y_pred=all_preds,
        meta_eval=meta_eval,
        scored_genes=list(bundle.context.scored_genes),
        fold_ids=all_fold_ids,
        k_scored=all_k_scored,
        scheme=scheme,
    )

    if save_oof_dir is not None and exp_tag is not None:
        save_oof_dir.mkdir(parents=True, exist_ok=True)
        save_kwargs: dict[str, np.ndarray] = {
            "val_idx": all_val_idx,
            "preds": all_preds.astype(np.float32),
            "fold_ids": all_fold_ids,
            "k_scored": all_k_scored,
        }
        if all_pred_var is not None:
            save_kwargs["pred_var"] = all_pred_var.astype(np.float32)
        np.savez_compressed(save_oof_dir / f"{exp_tag}_{scheme}.npz", **save_kwargs)

    return result, all_val_idx, all_preds


def fit_predict_test(
    bundle: DataBundle,
    model_factory: Callable[[], PerturbModel],
    include_extra_lines: bool = True,
) -> np.ndarray:
    """Refit on all training data (optionally excluding extra_line) and predict test."""
    if include_extra_lines:
        tr_mask = np.ones(len(bundle.meta), dtype=bool)
    else:
        tr_mask = ~bundle.meta["extra_line"].to_numpy(dtype=bool)

    meta_tr = bundle.meta.loc[tr_mask].reset_index(drop=True)
    x_tr = bundle.x_all[tr_mask]

    model = model_factory()
    model.fit(meta_tr, x_tr, bundle.context)
    return model.predict(bundle.test_df[["id", "line", "target_gene", "target_symbol"]])


def write_test_submission(
    bundle: DataBundle,
    preds: np.ndarray,
    filename: str,
) -> tuple[Path, dict[str, object]]:
    """Build, validate, and save a submission CSV under ``submissions/``."""
    sub_df = pd.concat(
        [
            bundle.test_df[["id"]].reset_index(drop=True),
            pd.DataFrame(preds, columns=list(bundle.context.scored_genes)),
        ],
        axis=1,
    )
    out_path = get_submissions_dir() / filename
    save_submission(sub_df, out_path, validate=True)
    from knockdown.submission import validate_submission

    report = validate_submission(out_path)
    return out_path, report


def _next_registry_id(csv_path: Path, prefix: str) -> str:
    if not csv_path.is_file():
        return f"{prefix}-001"
    with csv_path.open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return f"{prefix}-001"
    id_col = "sub_id" if prefix == "SUB" else "exp_id"
    nums = []
    for r in rows:
        val = str(r.get(id_col) or "")
        if val.startswith(f"{prefix}-"):
            try:
                nums.append(int(val.split("-")[1]))
            except (IndexError, ValueError):
                pass
    next_num = max(nums, default=0) + 1
    return f"{prefix}-{next_num:03d}"


def append_experiment_row(
    title: str,
    model_family: str,
    cv_scheme: str,
    cv_pearson: float,
    script: str,
    notes: str,
    exp_id: str | None = None,
    author: str = "cli",
    status: str = "done",
) -> str:
    """Append a structured experiment row to ``experiments/registry.csv``."""
    reg_path = get_project_root() / "experiments" / "registry.csv"
    assigned_id = exp_id or _next_registry_id(reg_path, "EXP")
    with reg_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                assigned_id,
                date.today().isoformat(),
                author,
                title,
                model_family,
                cv_scheme,
                f"{cv_pearson:.5f}",
                "",
                script,
                "local",
                status,
                notes,
            ]
        )
    return assigned_id


def append_submission_row(
    exp_id: str,
    filename: str,
    cv_pearson: float,
    notes: str,
    sub_id: str | None = None,
    validated: bool = True,
    submitted: bool = False,
) -> str:
    """Append a submission entry to ``submissions/registry.csv``."""
    reg_path = get_project_root() / "submissions" / "registry.csv"
    assigned_id = sub_id or _next_registry_id(reg_path, "SUB")
    with reg_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                assigned_id,
                date.today().isoformat(),
                exp_id,
                filename,
                f"{cv_pearson:.5f}",
                "",
                str(validated),
                str(submitted),
                notes,
            ]
        )
    return assigned_id

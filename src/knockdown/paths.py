"""Environment detection and path resolution for local and Kaggle runs."""

from __future__ import annotations

import os
from pathlib import Path

COMPETITION_SLUG = "inf8245ae-knockdown-responses"
KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_WORKING_ROOT = Path("/kaggle/working")


def is_kaggle() -> bool:
    """Return True when running inside a Kaggle kernel environment."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or KAGGLE_INPUT_ROOT.exists()


def get_project_root() -> Path:
    """Walk upward from this file or CWD to find the repo root containing pyproject.toml."""
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file():
                return candidate
    return Path.cwd().resolve()


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the directory holding the raw competition files."""
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(Path(data_dir))
    if env_dir := os.environ.get("KNOCKDOWN_DATA_DIR"):
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            KAGGLE_INPUT_ROOT / COMPETITION_SLUG,
            get_project_root() / "data" / "raw" / COMPETITION_SLUG,
        ]
    )
    for path in candidates:
        if (path / "test.csv").is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find competition data directory (checked: {searched}). "
        "See data/README.md for setup instructions."
    )


def get_processed_dir() -> Path:
    """Return directory for cached processed features/splits."""
    if is_kaggle():
        out = KAGGLE_WORKING_ROOT / "processed"
    else:
        out = get_project_root() / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_submissions_dir() -> Path:
    """Return directory for generated submission CSVs."""
    if is_kaggle():
        out = KAGGLE_WORKING_ROOT
    else:
        out = get_project_root() / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    return out

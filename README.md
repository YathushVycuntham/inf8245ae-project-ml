# INF8245AE — Knockdown Responses Baseline

Baseline repository for the **INF8245AE Perturb-seq Knockdown Responses** Kaggle competition (Fall 2026, Polytechnique Montréal).

## Repository Layout

- `data/` — Raw competition files (`data/raw/inf8245ae-knockdown-responses/`, gitignored) and cached intermediates (`data/processed/`, gitignored). See [data/README.md](data/README.md).
- `src/knockdown/` — Reusable Python package (`paths`, `data`, `metrics`, `submission`) shared between local runs and Kaggle notebooks.
- `notebooks/` — Exploratory analysis (`01_eda.ipynb`) and Kaggle-ready baseline workflow (`02_kaggle_baseline.ipynb`).
- `experiments/` — Shared experiment registry ([experiments/registry.csv](experiments/registry.csv)) and per-run notes; heavy model artifacts are gitignored.
- `submissions/` — Shared submission registry ([submissions/registry.csv](submissions/registry.csv)); `*.csv` submission files are gitignored.
- `report/` — LaTeX final report scaffold (`main.tex`, `images/`).
- `KNOWLEDGE.md` — Living knowledge base combining competition rules, course concepts, EDA findings, and empirical results.
- `.local/` — Fully gitignored personal workspace (`docs/`, `notes/`, `scratch/`) for local documents not worth committing.

## Quickstart (`uv` + Python 3.12)

1. Place the competition files under `data/raw/inf8245ae-knockdown-responses/` (see [data/README.md](data/README.md)).
2. Sync the base environment:
   ```bash
   uv sync
   ```
   Optional heavy modeling libraries (`torch`, `lightgbm`, `xgboost`):
   ```bash
   uv sync --extra models
   ```
3. Run lint check:
   ```bash
   uv run ruff check src
   ```
4. Launch JupyterLab locally:
   ```bash
   uv run jupyter lab
   ```
5. Validate a submission file before uploading to Kaggle:
   ```bash
   uv run python -m knockdown.submission submissions/<file>.csv
   ```

## Kaggle Workflow

- Work manually via the Kaggle Web UI (upload notebooks/submissions directly, or set up your own local connection if desired).
- `knockdown.paths.get_data_dir()` automatically switches between `data/raw/inf8245ae-knockdown-responses/` locally and `/kaggle/input/inf8245ae-knockdown-responses` when running inside Kaggle.

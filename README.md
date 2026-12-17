# INF8245AE — Knockdown Responses (Team Babbage)

Modeling repository for the **INF8245AE Perturb-seq Knockdown Responses** Kaggle competition (Fall 2026, Polytechnique Montréal).

> **Note on the `report` branch:** For the written report, slide deck, and the official submitted in-curriculum model (`final.ipynb`, `SUB-049` / `SUB-050`), please see the **`report`** branch. While that model stays strictly within the course curriculum, it is **not** our highest-scoring leaderboard model — this branch (`yathush` / `main`) continues iterating beyond course scope (diffusion / rectified-flow bridges, Cross-Gene Transformers, CatBoost, and Optuna blending) to maximize Private LB ranking strictly within Kaggle competition data rules.

## Repository Layout

- `data/` — Raw competition files (`data/raw/inf8245ae-knockdown-responses/`, gitignored). See [data/README.md](data/README.md).
- `src/knockdown/` — Reusable Python package (`paths`, `data`, `cv`, `metrics`, `runner`, `submission`, `models/`) shared between local runs and Kaggle scripts.
- `scripts/` — Full iterative modeling pipeline (Ridge/ALS/GP baselines, BioAug/SWA ResNets, MoE, FlowBridge / Cross-Gene DiT / Cross-Gene Axial Transformer / Latent DDIM GPU scripts, 3-stage `DynBeta` XGB/LGB/CatBoost/MLP/Transformer meta-pipeline, and Optuna/GA search).
- `notebooks/` — Exploratory analysis (`01_eda.ipynb`) and Kaggle-ready baseline workflow (`02_kaggle_baseline.ipynb`).
- `experiments/` — Shared experiment registry ([experiments/registry.csv](experiments/registry.csv)) and per-run notes; heavy model artifacts are gitignored.
- `submissions/` — Shared submission registry ([submissions/registry.csv](submissions/registry.csv)); `*.csv` submission files are gitignored.
- `KNOWLEDGE.md` — Living knowledge base combining competition rules, EDA findings, and empirical results.
- `.local/` — Fully gitignored personal workspace (`docs/`, `notes/`, `scratch/`, Kaggle kernel push folders).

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

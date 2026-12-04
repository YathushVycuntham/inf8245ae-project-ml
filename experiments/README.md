# Experiments Tracking

Keep a shared, lightweight record of what was tried, what CV setup was used, and how it performed — both locally and on Kaggle — so the team can trace the full progression for the final LaTeX report.

## Workflow

1. Add a row to [`registry.csv`](registry.csv) for every meaningful experiment (`EXP-001`, `EXP-002`, ...).
2. Optionally create a folder `EXP-XXX_<short_name>/` (copy [`TEMPLATE_EXP.md`](TEMPLATE_EXP.md) as `README.md`) to store:
   - **Committed**: `README.md`, `config.yaml` / `config.json`, `metrics.json`, lightweight summary tables.
   - **Gitignored**: checkpoints (`*.pt`, `*.ckpt`, `*.pkl`), large OOF/prediction arrays (`*.parquet`, `*.npy`, `*.npz`), and raw plot dumps (`*.png`, `*.pdf` — promote report-worthy figures to `report/images/`).

## Guidelines

- Record the exact `cv_scheme` alongside `cv_pearson` (e.g., `provided_fold` vs `5fold_grouped_gene`). Scores across different CV schemes are not directly comparable.
- Log failed ideas and negative results too — they are essential evidence for [`../KNOWLEDGE.md`](../KNOWLEDGE.md) and [`../report/main.tex`](../report/main.tex).

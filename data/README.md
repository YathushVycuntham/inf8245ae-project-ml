# Data Directory

## Structure

- `raw/inf8245ae-knockdown-responses/` — Competition files (gitignored).
  - `train.parquet`
  - `test.csv`
  - `baseline_expression.csv`
  - `genes.csv`
  - `line_mean_response.csv`
  - `sample_submission.csv`
  - `README.md`
  - `ATTRIBUTION.md`
- `processed/` — Cached splits, preprocessed features, or intermediate parquet/numpy artifacts (gitignored).

## Teammate Setup

1. Download the `inf8245ae-knockdown-responses` dataset from Kaggle.
2. Extract it into `data/raw/inf8245ae-knockdown-responses/` so `data/raw/inf8245ae-knockdown-responses/train.parquet` exists.
3. On Kaggle Notebooks, `knockdown.paths.get_data_dir()` automatically resolves `/kaggle/input/inf8245ae-knockdown-responses` when present.

## Competition Data Rules

- **Use only the competition files above.** Do not download external perturbation, expression, or gene-annotation datasets, and do not use pretrained biological models or gene embeddings.
- Distributed under CC BY-NC-SA 4.0 for INF8245AE coursework only.

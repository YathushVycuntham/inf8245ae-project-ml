# Submissions Tracking

Submission CSVs are ~17 MB each, so `submissions/*.csv` files are gitignored. Track every candidate and uploaded submission in [`registry.csv`](registry.csv).

## Workflow

1. Save generated submission CSVs under `submissions/` (e.g., `submissions/SUB-001_exp001_baseline.csv`).
2. Validate before uploading to Kaggle:
   ```bash
   uv run python -m knockdown.submission submissions/SUB-001_exp001_baseline.csv
   ```
   The validator checks:
   - Exact row count (`3,278`) and exact `id` order matching `sample_submission.csv`
   - Exact `501` columns (`id` + `500` scored Ensembl gene IDs)
   - No `NaN`, `inf`, or `-inf` values
   - Constant-prediction row detection (constant rows yield Pearson correlation `0`)
3. Log the submission in [`registry.csv`](registry.csv) with its linked `exp_id`, local `cv_pearson`, and Kaggle `lb_pearson`.

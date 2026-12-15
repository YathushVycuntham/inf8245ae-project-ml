# INF8245AE — Predicting Perturb-seq Knockdown Responses (Team Babbage)

Final project repository for the **INF8245AE Machine Learning** Kaggle competition (Fall 2026, Polytechnique Montréal).

- **Kaggle Team:** `Babbage` (Yathush Vycuntham, Cédric Andy Vaval, Timothy Lau)
- **Primary Parsimonious Model (`SUB-050`, 6 clean pillars):** `0.67666` nested 10-fold CV (exact `0.67666` under strict gene-disjoint audit) $\to$ **`0.68106` Public LB**
- **Leaderboard-Maximizing Model (`SUB-049`, 12-model scaling):** `0.67717` nested 10-fold CV $\to$ **`0.68194` Public LB (#1 overall)**
- **Validation Alignment:** `12/12` strictly monotonic CV-to-Public-LB submissions (`r = 0.9994`)

---

## Quickstart & Exact Reproduction (`final.ipynb`)

1. Place the Kaggle competition data files (`train.parquet`, `test.csv`, `genes.csv`, `baseline_expression.csv`, `line_mean_response.csv`, `sample_submission.csv`) under `data/raw/inf8245ae-knockdown-responses/`.
2. Install dependencies with [`uv`](https://docs.astral.sh/uv/) (Python 3.12):
   ```bash
   uv sync --extra models
   ```
3. Run **`final.ipynb`** end-to-end without modifications:
   - Automatically fixes all global random seeds (`SEED = 42`).
   - Reuses cached OOF/test artifacts when present (runs the full 3-stage meta-pipeline in ~5 min on CPU), or automatically trains any missing base pillar from scratch (set `RETRAIN_BASE_MODELS = True` to force full retraining across all 6 pillars).
   - Writes and validates `submissions/final_predictions.csv` (`3278 × 501`, `0` NaNs, `0` constant rows) and checks exact reproduction against `SUB-050`.

---

## Repository Structure

- `final.ipynb` — End-to-end deterministic reproduction notebook for our primary 6-pillar model (`SUB-050`).
- `src/knockdown/` — Core reusable Python package (`paths`, `data`, `cv`, `metrics`, `runner`, `submission`, `models/`).
- `scripts/` — Clean iterative modeling scripts:
  - Linear, factorization & kernel baselines: `run_baseline.py` (`Steps 0–10, 15`), `run_multiview_gp.py` (`Step 30`).
  - PyTorch GPU neural & MoE pillars: `kaggle_gpu_pure_resnet.py` (`Steps 11–12`), `kaggle_gpu_tg_prior_resnet.py` (`Steps 13–14`), `kaggle_gpu_crossline_attn_ortho.py` (`Step 16`), `kaggle_gpu_bioaug_resnet.py` (`Steps 17–18`), `kaggle_gpu_swa_grok_resnet.py` (`Steps 19–20`), `kaggle_gpu_unified_moe.py` (`Step 21`), `kaggle_gpu_flow_bridge.py` (`Steps 22–23`), `kaggle_gpu_unified_moe4.py` (`Step 26`).
  - Ensembling & 3-stage meta-pipeline: `eval_oof_stack.py`, `bayesian_stack.py`, `a3_tolong_xgb_refiner.py`, `level3_ensemble_refiner.py`, `level3_curriculum_v2.py`, `level3_unified_curriculum.py`.
  - Report figures: `make_report_figures.py` (regenerates all 7 figures in `report/images/`).
- `notebooks/` — Initial exploratory analysis (`01_eda.ipynb`) and baseline notebook (`02_kaggle_baseline.ipynb`).
- `experiments/registry.csv` & `submissions/registry.csv` — Complete experiment and Kaggle submission logs.
- `report/` — Official ICLR 2027 4-page written report (`main.tex` $\to$ `main.pdf`), 10-minute + Q&A LaTeX Beamer slide deck (`slides.tex` $\to$ `slides.pdf`), and all exploratory/diagnostic figures (`report/images/`).
- `KNOWLEDGE.md` — Living knowledge base documenting dataset audits, hypotheses, and ablations.

---

## Building the Report and Slide Deck

```bash
cd report
pdflatex main.tex && pdflatex main.tex     # Strict 4-page ICLR report + Page 5 Contributions/Refs
pdflatex slides.tex && pdflatex slides.tex # 10-min Beamer talk (11 slides) + 3 Q&A backups
```

# INF8245AE — Predicting Perturb-seq Knockdown Responses (Team Babbage)

Final project repository for the **INF8245AE Machine Learning** Kaggle competition (Fall 2026, Polytechnique Montréal). Strictly uses only the six official competition files and zero external biological databases or pretrained embeddings.

- **Kaggle Team:** `Babbage` (Yathush Vycuntham, Cédric Andy Vaval, Timothy Lau)
- **Primary Final Submission (`SUB-106`, 23-model `Master v11` + `PureXForm-XL` + KL Stage-4):** `0.68190` nested 10-fold CV $\to$ **`0.68435` Public LB** (`9/10` folds & `98.8%` 904-gene bootstrap over `SUB-103`, `4/4` cell lines positive)
- **Second Private-LB Submission (`SUB-101`, 22-model `Master v9-EDA` Generalization Hedge):** `0.68156` 10-fold CV / **`0.68167` strict 0%-gene-overlap `GroupKFold`** (`99.4%` bootstrap, `8/8` line $\times$ CV cells positive) $\to$ **`0.68410` Public LB**
- **Validation Alignment:** `22/22` strictly monotonic calibrated CV-to-Public-LB progression (`0.63246` $\to$ `0.68194` core 12m milestone $\to$ `0.68435` final 23m champion)

---

## Quickstart & Exact Reproduction (`final.ipynb`)

1. Place the six official Kaggle competition data files (`train.parquet`, `test.csv`, `genes.csv`, `baseline_expression.csv`, `line_mean_response.csv`, `sample_submission.csv`) under `data/raw/inf8245ae-knockdown-responses/`.
2. Install dependencies with [`uv`](https://docs.astral.sh/uv/) (Python 3.12):
   ```bash
   uv sync --extra models
   ```
3. Run **`final.ipynb`** end-to-end:
   - Fixes all global random seeds (`SEED = 42`).
   - Orchestrates all **23 diverse base models** (Ridge, Multi-View & Heteroscedastic GPs, BioAug/SWA ResNets, View-Isolated MoEs, FlowBridge, Latent DDIM, Pathway/BiDir Perceivers, RectifiedFlow-ICL v1/v2, 6,546-Gene Graph Diffusion, Variational Dirichlet Pathway Mixtures, and Direct 500-Gene AdaLN-Zero Transformer), **`Master v10-EDA`** (10 Stage-3 heads w/ `PureXForm` + fixed KL Stage-4), **`PureXForm-XL`** (`d=128, 3L`, 23m incl. `Step 50`), and final 11-head KL Stage-4 fusion (`scripts/build_sub106_final.py`).
   - **Zero pre-computed cache required:** on a fresh clone with only the six official data files, running all cells trains every base model, `Master v10-EDA`, and `PureXForm-XL` from scratch (deterministic `SEED = 42`) and reconstructs the final 11-head KL Stage-4 submission automatically, reproducing the same CV (`0.68190`) and Public LB (`0.68435`) results.
   - Writes and validates `submissions/final_predictions_SUB106.csv` (`3278 × 501`, `0` NaNs, `0` constant rows, verified `u_lm` OOF $\leftrightarrow$ Test cosine parity).

---

## Repository Structure

- `final.ipynb` — End-to-end deterministic reproduction notebook for our final **23-model `Master v11 + PureXForm-XL` champion (`SUB-106`, `0.68435` Public LB)**.
- `src/knockdown/` — Core reusable Python package (`paths`, `data`, `cv`, `metrics`, `runner`, `submission`, `models/`).
- `scripts/` — Full iterative modeling pipeline:
  - Linear, factorization & kernel baselines: `run_baseline.py` (`Steps 0–10, 15`), `run_multiview_gp.py` (`Step 30`).
  - Core GPU neural, MoE & flow pillars: `kaggle_gpu_bioaug_resnet.py` (`Steps 17–18`), `kaggle_gpu_swa_grok_resnet.py` (`Steps 19–20`), `kaggle_gpu_unified_moe.py` (`Step 21`), `kaggle_gpu_flow_bridge.py` (`Steps 22–23`), `kaggle_gpu_unified_moe4.py` (`Step 26b`).
  - Orthogonal late-stage GPU pillars: `kaggle_gpu_latent_ddim.py` (`Step 34`), `colab_gpu_pathway_perceiver_v2.py` (`Step 40b`), `kaggle_gpu_rectified_flow_icl.py` (`Step 42`), `kaggle_gpu_rectified_flow_icl_v2.py` (`Step 42c`), `colab_gpu_bidir_pathway_perceiver.py` (`Step 44`), `kaggle_gpu_bidir_perceiver_v3.py` (`Step 45`), `kaggle_gpu_gene_graph_6546_v2.py` (`Step 46b`), `kaggle_gpu_dirichlet_pathway_mixture.py` (`Step 48`), `kaggle_gpu_dirichlet_mixture_v2.py` (`Step 48b`), `kaggle_gpu_gene500_transformer.py` (`Step 50`).
  - 4-Stage `DynBeta` + `PureXForm-XL` + KL Stage-4 Meta-Pipeline & Final Fusion: `bayesian_stack.py`, `level3_curriculum_v2.py`, `level3_unified_curriculum.py`, `level3_master_v3.py`, `protein_complex_eb_post.py`, `build_sub106_final.py`.
  - Report figures: `make_report_figures.py` (regenerates all 7 figures in `report/images/`).
- `notebooks/` — Exploratory analysis (`01_eda.ipynb`) and baseline workflow (`02_kaggle_baseline.ipynb`).
- `experiments/registry.csv` & `submissions/registry.csv` — Complete experiment and Kaggle submission logs (`EXP-001`–`EXP-107`).
- `report/` — Written ICLR-style report (`main.tex` $\to$ `main.pdf`), Beamer slide deck (`slides.tex` $\to$ `slides.pdf`), and figures (`report/images/`).
- `KNOWLEDGE.md` — Living knowledge base documenting dataset audits, hypotheses, and ablations.

---

## Building the Report and Slide Deck

```bash
cd report
pdflatex main.tex && pdflatex main.tex     # Written report
pdflatex slides.tex && pdflatex slides.tex # Beamer slide deck + Q&A backups
```

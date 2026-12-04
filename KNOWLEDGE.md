# Usable Knowledge Base — INF8245AE Knockdown Responses

Living, evidence-driven reference for the **INF8245AE Perturb-seq Knockdown Responses** competition. Keep entries factual, cite CV schemes when recording numbers, and evaluate all modeling hypotheses neutrally against empirical validation.

---

## 1. Competition Rules & Metric Mechanics

- **Task**: Predict post-CRISPRi expression changes over `500` scored genes (`genes.csv` where `scored == True`) for `3,278` `(line, target_gene)` test pairs across four scored cell lines (`K562`, `RPE1`, `Jurkat`, `HepG2`).
- **Overlap Guarantee**: All `3,278` test rows (`1,807` unique knocked-down genes) correspond to genes knocked down in at least one other cell line in `train.parquet` (`2,050` unique `target_gene`s in train).
- **Evaluation Metric**:
  - Entry-wise Pearson correlation between predicted and true response over the `500` scored genes, **skipping the knocked-down gene** if it is among them.
  - Leaderboard score is the **mean** across entries.
  - Any row with constant predictions scores **`0`**.
  - Because Pearson correlation is invariant to positive linear scaling and additive shifts *per entry*, relative gene-to-gene ordering and shape within each 500-gene vector matter more than row-wise mean/scale calibration (though MSE/cosine-like losses remain natural surrogates).
- **Strict Data Rules**:
  - Use **only** the provided competition files.
  - Do **not** download external perturbation, expression, or gene-annotation data.
  - Do **not** use pretrained biological models or pretrained gene embeddings.

---

## 2. Verified Dataset Facts & Quirks

- **`train.parquet`**: `8,497` rows × `6,553` columns (`7` metadata cols + `6,546` measured genes).
  - Metadata columns: `id`, `line`, `target_gene`, `target_symbol`, `n_cells`, `fold`, `extra_line`.
- **Line & Fold Breakdown**:

| Line | `extra_line` | `fold=train` | `fold=val` | `test.csv` | `n_control_cells` | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `K562` | `False` | 957 | 279 | 814 | 91,307 | Replogle et al. (2022) |
| `RPE1` | `False` | 926 | 297 | 827 | 14,190 | Replogle et al. (2022) |
| `Jurkat` | `False` | 941 | 287 | 822 | 12,013 | Nadig et al. (2025) |
| `HepG2` | `False` | 925 | 310 | 815 | 4,976 | Nadig et al. (2025) |
| `HCT116` | `True` | 1,771 | 0 | 0 | `NaN` | X-Atlas/Orion (2025) |
| `HEK293T` | `True` | 1,804 | 0 | 0 | `NaN` | X-Atlas/Orion (2025) |

- **Response Centering (`line_mean_response.csv`)**:
  - Response = `log(1 + CP10K_kd) - log(1 + CP10K_ctrl)` minus the per-line average over training entries.
  - `line_mean_response.csv` stores the subtracted per-line averages (useful if modeling uncentred responses or cross-lab offsets).
- **Missing Values (`NaN`)**:
  - `21,595` total `NaN`s in the `train.parquet` response matrix (`~1,046–1,073` per scored line; `~8,604–8,763` per extra line; `149–215` within the 500 scored genes per line).
  - Losses and evaluation metrics must mask `NaN` targets cleanly rather than dropping whole rows or leaking `0` imputations into loss targets.
- **Pseudobulk Pooling Noise (`n_cells`)**:
  - Each row pools `n_cells` cells; smaller `n_cells` (and smaller `n_control_cells`, e.g. `HepG2`) implies higher measurement variance.
- **Public / Private Test Split**:
  - Split roughly 50/50 by **different knocked-down genes** (not random rows).

---

## 3. Course & Methodological Toolkit (INF8245AE Lectures 1–12)

All candidate model families and techniques below are listed neutrally as hypotheses to benchmark empirically under consistent cross-validation:

### Validation, Leakage & Stacking (Lectures 9–10)
- **Match Test Arrival Structure**: Validation folds must respect the `(line, target_gene)` structure (e.g., the provided `fold` split or gene-grouped K-fold) so the same perturbation is held out in the target line as at test time.
- **Zero-Leakage Inside Folds**: Scaling, PCA/SVD, feature selection, target encoding, and hyperparameter selection must be fit strictly inside training folds.
- **Selection Optimism**: Minimizing CV across many trials underestimates generalization error; verify major choices via nested CV or untouched checks.
- **Out-of-Fold (OOF) Stacking**: Combine diverse models via a meta-model fit strictly on OOF predictions (not in-sample predictions, which overweight overfit base learners).

### Linear, Kernel & Dimensionality Reduction Methods (Lectures 1–2, 5, 8, 11–12)
- **Linear & Regularized Regression**: Ridge ($L_2$), Lasso ($L_1$), and multi-output low-rank linear maps over perturbation/cell-line features.
- **Latent Subspaces**: PCA / truncated SVD on the `6,546` measured genes or `baseline_expression.csv` (fit on training data only).
- **Kernels & Gaussian Processes (GPs)**: Kernel Ridge Regression and $\mathcal{GP}(0, k)$ models where predictions revert smoothly toward the prior away from observed perturbations and hyperparameters can be tuned via validation or marginal likelihood.

### Tree Ensembles & Boosting (Lectures 8–9)
- **Random Forests & Gradient Boosting / XGBoost / LightGBM**: Effective on structured tabular meta-features (`n_cells`, baseline expression summaries, cross-line statistics, target-gene embeddings derived inside folds); control interaction order via depth and variance via shrinkage $\eta$ and leaf regularization ($\lambda, \gamma$).

### Deep Networks & Regularization (Lectures 6–7, 10–11)
- **MLPs & Residual Architectures**: Skip connections, `LayerNorm` / `RMSNorm`, Adam with cosine learning-rate decay, early stopping, weight decay, and dropout.

### Bayesian Learning, Uncertainty & Graphical / Causal Structure (Lectures 11–12)
- **Bayesian Linear Regression**: Gaussian prior $\mathcal{N}(0, \tau^2 I)$ yields the ridge posterior mean plus predictive uncertainty $\sigma^2 + \phi_*^\top S_N \phi_*$.
- **Mean-and-Variance Networks**: Jointly predict $(\mu_\theta(x), s_\theta(x))$ under Gaussian NLL to capture input-dependent aleatoric noise (directly relevant to varying `n_cells` / `n_control_cells`), or weight training losses by inverse variance.
- **Bayesian Neural Networks (BNNs) & Approximations**: Weight decay as MAP under Gaussian priors, Last-Layer Laplace ($\mathcal{N}(\hat{\theta}_{\text{MAP}}, H^{-1})$), MC Dropout, and Deep Ensembles (combining aleatoric variance and epistemic model disagreement, while remaining alert to overconfidence under `extra_line` / cross-lab distribution shift).
- **Graphical / Causal Gene-Network Framing**: Because CRISPRi knockdowns are causal interventions on `target_gene`, empirical gene-gene covariance/precision graphs, directed acyclic / Bayesian networks, or shared regulatory factor models learned solely from training perturbations can serve as structured priors or relational features.

---

## 4. Exploratory Insights (To Be Populated from `01_eda.ipynb`)

- *Pending EDA*: Distribution of `n_cells` across lines and correlation with response norm / replicate agreement.
- *Pending EDA*: Cross-line correlation of identical `target_gene` responses among `K562`, `RPE1`, `Jurkat`, `HepG2`, `HCT116`, and `HEK293T`.
- *Pending EDA*: Signal-to-noise differences between the `500` scored genes and the remaining `6,046` auxiliary genes.

---

## 5. Validated Findings & Dead Ends

| Date | Exp ID | Hypothesis / Change | CV Scheme | CV Delta | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *TBD* | | | | | |

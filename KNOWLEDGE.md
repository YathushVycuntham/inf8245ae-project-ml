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

## 4. Exploratory Insights (Verified from Data Audit & `01_eda.ipynb`)

- **Exact `(scored_line × target_gene)` partition**: Across the 4 scored lines (`K562`, `RPE1`, `Jurkat`, `HepG2`) and `2,050` unique `target_gene`s (`8,200` total pairs), `4,922` pairs are in `train.parquet` and `3,278` are in `test.csv` (`0` duplicates, `0` train/test overlap, `0` test rows relying solely on `extra_line`s). Test rows have `k_scored ∈ {1: 1,080 (32.9%), 2: 1,502 (45.8%), 3: 696 (21.2%)}`, which our `4,562`-row multi-line Cross-Line CV matches (`1: 1,502 (32.9%), 2: 2,088 (45.8%), 3: 972 (21.3%)`).
- **`extra_line` (`HCT116`, `HEK293T`) coverage vs. skew**: `90.5%` of `test.csv` rows appear in $\ge 1$ `extra_line` (`86.6%` `HCT116`, `87.9%` `HEK293T`), and `sample_submission.csv` matches the unweighted mean across all 6 lines (`max_abs_diff = 4.95e-6`). However, `extra_line`s make up `42.1%` (`3,575 / 8,497`) of `train.parquet` and have ~2× smaller amplitude (`mean_RMS` `0.061–0.067` vs `0.078–0.161`). Using them **strictly as source predictors (`X`)** (Steps 1–2) or **downweighted (`w_extra = 0.25`)** in ALS (Step 3) captures the signal without cross-lab target skew.
- **`NaN` decomposition**: `21,595` total `NaN`s = `7,295` self-knockdowns (always `NaN` when `target_gene` is in the `6,546` columns) + `14,300` non-self `NaN`s (driven mainly by 4 non-scored genes completely `NaN` in `HCT116` and `HEK293T`: `ENSG00000112096`, `ENSG00000130723`, `ENSG00000167747`, `ENSG00000196312`).
- **`n_cells` noise & cross-line structure**: `corr(log10(n_cells), RMS_response)` is negative in all 6 lines (`HCT116`: `-0.558`, `HEK293T`: `-0.600`, `Jurkat`: `-0.440`, `RPE1`: `-0.367`, `K562`: `-0.354`, `HepG2`: `-0.183`). Because `test.csv` omits `n_cells`, `n_cells` is strictly a source-observation reliability weight. Pairwise same-gene Pearson correlations over the 500 scored genes vary substantially (`K562–Jurkat`: `0.420`, `RPE1–HepG2`: `0.417` vs `RPE1–HEK293T`: `0.210`).

---

## 5. Validated Findings & Dead Ends

| Date | Exp ID | Hypothesis / Change | CV Scheme | CV Score (Delta) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-03 | `EXP-001/002/003` | Step 0: Anchor mean (`extra_lines=none`) | `5fold / 10fold / provided_val` | `0.40510 / 0.40510 / 0.39062` | Anchor (scored-only) |
| 2026-12-03 | `EXP-004/005/006` | Step 0: Anchor mean (`extra_lines=source_only`) | `5fold / 10fold / provided_val` | `0.43967 / 0.43967 / 0.42902` (`+0.03457` 5f) | Keep `extra_line`s |
| 2026-12-03 | `EXP-007/008/009` | Step 1: Weighted shrunk mean (`none`) | `5fold / 10fold / provided_val` | `0.41914 / 0.41943 / 0.39821` (`+0.01404` 5f) | Keep |
| 2026-12-03 | `EXP-010/011/012` | Step 1: Weighted shrunk mean (`source_only`) | `5fold / 10fold / provided_val` | `0.45819 / 0.45832 / 0.44400` (`+0.01852` 5f) | Keep (`SUB-001`) |
| 2026-12-03 | `EXP-013/014/015` | Step 2: Pairwise Ridge `6,546->500` (`none`) | `5fold / 10fold / provided_val` | `0.59081 / 0.59736 / 0.57778` (`+0.17167` 5f) | Keep |
| 2026-12-03 | `EXP-016/017/018` | Step 2: Pairwise Ridge `6,546->500` (`source_only`, `alpha>=10`) | `5fold / 10fold / provided_val` | `0.62171 / 0.62573 / 0.61811` (`+0.16352` 5f) | Keep (`SUB-002`) |
| 2026-12-03 | *Ablation* | Step 2 with `alpha_grid` down to `0.3` | `provided_val` | `0.61540` (`-0.00271` vs `alpha>=10`) | Dead end (LOO overfits `alpha<10`) |
| 2026-12-03 | `EXP-019/020/021` | Step 3: Masked ALS (`rank=64, reg=20, w_ex=0.25, ab=0.2`) | `5fold / 10fold / provided_val` | `0.59407 / 0.59768 / 0.58813` | Keep for diversity (`SUB-003`) |
| 2026-12-03 | `EXP-022/023` | Nested OOF Simplex Stack (`Step 1+2+3`, by line, row z-scored) | `5fold / 10fold` | `0.62295 / 0.62670` (LB **`0.63246`**) | Keep (`SUB-004`) |
| 2026-12-04 | `EXP-024..026` | Step 4: 4-Line Multi-Task Bayesian GP (`Cos+RBF`, heteroscedastic `n_cells`, soft-norm Y) | `5fold / 10fold / provided_val` | `0.63013 / 0.63371 / 0.62361` (`+0.00798` vs Step 2) | Keep (`SUB-005`) |
| 2026-12-04 | `EXP-027..029` | Step 5: Pairwise Non-Linear Cosine+RBF GP + Bayesian Precision PoE | `5fold / 10fold / provided_val` | `0.61822 / 0.62355 / 0.61227` | Keep for diversity (`SUB-006`) |
| 2026-12-04 | `EXP-030..032` | Step 6: Latent-Residual LightGBM (top-24 exact-LOO SVD residual modes + bio features) | `5fold / 10fold / provided_val` | `0.59752 / 0.59841 / 0.59652` | Keep (`SUB-008`) |
| 2026-12-04 | `EXP-035/036` | Step 7: PyTorch Direct-Pearson FiLM Residual MLP (5-seed Deep Ensemble) | `10fold / provided_val` | `0.61958 / 0.60215` (huge stack diversity `+0.00332`!) | Keep (`SUB-007`) |
| 2026-12-04 | `EXP-033/034` | Step 8: Full 6-Line Multi-Task Bayesian GP (`c_extra=2.5`, `p_cell=1.3`, `Lap+Cos+Poly`) | `10fold / provided_val` | `0.64283 / 0.63272` (`+0.00912` vs Step 4!) | Best single model (`SUB-009`) |
| 2026-12-04 | `EXP-037` | Level-2 Bayesian Context-Gated Stack (`Steps 2–8`, 7 diverse families) | `10fold` | `0.64869` (`+0.02199` vs `SUB-004`) | Keep (`SUB-010`) |
| 2026-12-04 | `EXP-038/039` | Step 10: Sharp Pairwise GP (`Lap+Cos+Poly` + Bayesian Precision PoE) | `10fold / provided_val` | `0.62551 / 0.61406` (`+0.00196` vs Step 5) | Keep (`SUB-012`) |
| 2026-12-04 | `EXP-040/041` | Step 9: 6-Line Direct-Pearson SVD-384 FiLM MLP (`w_extra=0.35`, 5-seed Ensemble) | `10fold / provided_val` | `0.63285 / 0.61666` (`+0.01327` vs Step 7!) | Strongest neural model (`SUB-011`) |
| 2026-12-04 | `EXP-042` | Level-2 Bayesian Gated Stack (10 models: Steps 2–10 + Kaggle GPU MLP) | `10fold` | `0.65137` (`0.65151` w/ OOF `pred_var`, LB `0.65683`) | Superseded (`SUB-013`, #8 LB) |
| 2026-12-05 | *NN Ablations* | `skip=none`, `SVD-160+sk500`, `in_drop=0.45`, `hidden_drop=0.15`, `wd=0.07`, `d=1, h=640`, `aux_256(0.20)` + Mixup + Gaussian noise | `provided_val` (2 seeds) | `0.64168` (`+0.02502` vs Step 9 `0.61666`; 55/45 w/ Step 8 = `0.64983`) | Golden config for Step 11 GPU |
| 2026-12-05 | *Step 11 / 12 GPU* | Kaggle T4 GPU `PureAuxResNet`: Model A `SVD-160+sk500` (80 nets) & Model B `Raw-6546` (50 nets) | `10fold` | **`0.65771`** / **`0.64716`** (`55/45 = 0.66022`) | Best single neural models (`SUB-014`, `SUB-015`) |
| 2026-12-05 | `EXP-043` | Level-2 Bayesian Gated Stack (all 12 models: Steps 2–12) | `10fold` | `0.66324` (`Static=0.66326`) | Superseded by parsimonious 6-model (`SUB-016`) |
| 2026-12-05 | `EXP-044` | Parsimonious 6-Model Gated Stack (`Steps 2, 5, 8, 10, 11, 12`, `l2=0.05`) | `10fold` | `0.66335` (`+0.01198` vs `EXP-042`, LB `0.66907`) | Superseded (`SUB-017`, #4 LB) |
| 2026-12-05 | *Prior Ablations* | `+tg_prior_71` (`G_readout[:64]` + 6-line `baseline_expression`) in `PureAuxResNet`; `Pure TargetGene Ridge` | `provided_val / 10fold` | `0.64450` (`+0.00282`; `55/45 w/ Step 8 = 0.65188`, `+0.00205`); `0.28937` | Validated for Step 13–14 |
| 2026-12-06 | *Step 13 / 14 GPU* | Kaggle T4 GPU `TGPriorAuxResNet`: Model C `TG-Prior SVD-160` (80 nets) & Model D `TG-Prior Raw-6546` (50 nets) | `10fold` | **`0.66021`** (`10/10 folds` > Step 11) / **`0.64802`** (`55/45 = 0.66182`) | Best single models (`SUB-018`, `SUB-019`) |
| 2026-12-06 | `EXP-045` | **8-Model Bayesian Gated Stack (`Steps 2, 5, 8, 10, 11, 12, 13, 14`, `l2=0.30`)** | `10fold` | **`0.66562`** (`+0.00227` vs `EXP-044`, LB **`0.67034`**) | **Current Best (`SUB-020`, #3 LB)** |
| 2026-12-06 | *Residual Analysis* | `line_mean_response` = PC1 (`cos=0.98–0.996`); `83.6%` hard `RPE1` errors flip sign on `v1`; `corr(Step15, Step8)=0.989` | `10fold` | `1D v1 oracle = +0.0976 RPE1 / +0.0486 mean` | Motivated Subspace Decomposition + Cross-Line Attn |
| 2026-12-06 | `EXP-046/047` | `SubspaceBayesianGPModel` (`y = c_hat * u_line + y_perp`, `c_scale=1.2`) | `provided_val / 10fold` | **`0.63438` / `0.64346`** (`+0.00166` / `+0.00063` vs Step 8) | Best non-neural GP (`5_pillar_sub15 = 0.66532`) |
| 2026-12-06 | *Step 16 GPU* | Kaggle T4 GPU `CrossLineAttnSubspace` (100 nets: 6-line Cross-Attn + `c_delta*u_line` + 40% within-line Mixup) | `10fold` | **`0.66264`** (`RPE1 = 0.69615`!) | Best single model (`SUB-021`) |
| 2026-12-06 | `EXP-048` | **Parsimonious 5-Pillar Gated Stack (`Steps 2, 10, 14, 15, 16`, `l2=0.30`)** | `10fold` | **`0.66676`** (`+0.00114` vs `EXP-045`, LB **`0.67084`**) | **Best Submitted (`SUB-023`, #3 LB)** |
| 2026-12-06 | `EXP-049` | Clean 6-Pillar Gated Stack (`Steps 2, 10, 13, 14, 15, 16`, `l2=10.0`) | `10fold` | `0.66702` (`Static=0.66707`) | Highest local CV (`SUB-024`) |
| 2026-12-06 | *Bio-Aug Ablation* | `Source-Line Subset Dropout (p=0.55) + Top-20 Pathway-Neighbor Mixup` (`140` ep) on `Step 16` | `provided_val` (2 seeds) | `0.64956` (`+0.00494` vs `0.64462`; `60/40 w/ Step 15 = 0.65635`, `+0.00365`) | Validated for Step 17–18 GPU |
| 2026-12-06 | *Step 17 / 18 GPU* | Kaggle T4 GPU `BioAug`: Model G `CrossLineAttnSubspace` (100 nets × 150 ep) & Model H `Raw-6546` (60 nets × 150 ep) | `10fold` | **`0.66605`** (`+0.00341`) / **`0.66325`** (`+0.01523`!; `65/35 = 0.67000`) | Best single neural pillars (`SUB-025`, `SUB-026`) |
| 2026-12-06 | `EXP-050` | Upgraded Parsimonious 5-Pillar Gated Stack (`Steps 2, 10, 15, 17, 18`, `l2=0.30`) | `10fold` | `0.67139` (`+0.00463` vs `EXP-048`, LB `0.67616`) | Superseded (`SUB-027`) |
| 2026-12-09 | *Step 19 / 20 GPU* | Kaggle T4 GPU `SWA-Grok-Distill`: Model I `Attn` (`wd=0.22`, SWA `0.9e-3`, 100 nets) & Model J `Raw-6546` (`wd=0.25`, SWA `0.7e-3`, 80 nets) + Jackknife TTA | `10fold` | `0.66264` (`RPE1 0.7017` > Step 17; `var -25%`) / `0.66122` (`k=1 0.6571` > Step 18; `var -49%`) | Strong low-variance regime (`SUB-028`, `SUB-029`) |
| 2026-12-09 | `EXP-051` | 5-Model Pure Ridge+NN Stack (`Steps 2, 17, 18, 19, 20`, `l2=0.02`, zero GPs) | `10fold` | `0.67297` (`+0.00158` vs `EXP-050`, `10/10` folds, LB `0.67671`) | Superseded (`SUB-030`) |
| 2026-12-11 | *Step 21 GPU* | Kaggle T4 GPU `UnifiedMoEResNet` (100 nets: 3 isolated expert trunks `SVD+Attn`, `Attn-Raw6546`, `Exact-LOO 30-pair Ridge` + soft MoE router + SWA + TTA) | `10fold` | **`0.66955`** (`+0.00350` vs Step 17; beats all 3 experts on `10/10` folds) | Best single model (`SUB-031`) |
| 2026-12-11 | *Step 22 / 23 GPU* | Kaggle T4 GPU `CrossLineFlowBridge` (80 nets, 6-step ODE bridge from LOO Ridge) & `Attn-Raw6546` (60 nets) | `10fold` | `0.66015` (1-step `~0.6667`, lowest NN corr `0.929–0.963`!) / `0.66365` | Massive generative diversity (`SUB-032`, `SUB-033`) |
| 2026-12-11 | `EXP-052` | Clean 5-Model Stack (`Steps 2, 17, 18, 21, 22`, `l2=0.02`, zero GPs, zero self-distill) | `10fold` | `0.67446` (`+0.00150` vs `EXP-051`) | Clean Level-2 stack (`SUB-034`) |
| 2026-12-11 | `EXP-053` | **Level-3 Assignment-3 `to_long` Residual XGBoost (`t=25` trees, `beta`-scaled margin, `std_nn` + `gene`) on `EXP-052`** | `10fold` | **`0.67481`** (`+0.00035` / `10/10` folds vs `EXP-052`, **`+0.00184`** vs `EXP-051`, LB **`0.67884`**) | **#1 Overall LB (`SUB-035`)** |
| 2026-12-11 | *Step 24 / 25 GPU* | Kaggle T4 GPU `SelfCondFlowBridge`: `24a` 1-step (`0.66394`), `24b` 3-step (`0.66034`), `25` Raw-6546 3-step (`0.65999`) | `10fold` | `+0.00000` in stack (`corr` w/ `Step 21` rose to `0.972–0.976` vs `Step 22`'s `0.963`) | Discarded from stack (zero bloat) |
| 2026-12-11 | *Step 26 GPU* | Kaggle T4 GPU `Unified4ExpertMoE` (100 nets, `wd=0.13`, +4th Bilinear `V_500 + baseline_target` Expert) | `10fold` | **`0.66981`** (`RPE1 0.7072`!; `+0.00005` in 6m stack `0.67451` due to `corr=0.994` w/ `Step 21`) | Best standalone model (`SUB-039`) |
| 2026-12-11 | `EXP-054` | **Core-Curriculum Zero-Diffusion Stack (`Steps 2, 17, 18, 21, 26`) + Level-3 A3 `to_long` XGB (`t=25`)** | `10fold` | `0.67387` L2 → **`0.67417`** L3 (`9/10` folds, LB **`0.67851`**; `-0.00064` CV / `-0.00033` LB vs `SUB-035`) | **Slot-2 Hedge (`SUB-040`)** |
| 2026-12-12 | `EXP-055` | **7-Model Stack (`Steps 2, 15, 17, 18, 21, 22, 26`) + Per-Line $\beta_l$ Level-3 `XGB+LGB` (`t=40`)** | `10fold` | `0.67454` L2 → **`0.67495`** L3 (`9/10` folds, LB **`0.67890`**; `+0.00014` CV / `+0.00006` LB vs `SUB-035`) | **Prior Peak w/ FlowBridge (`SUB-041`, `0.00001` off #1)** |
| 2026-12-12 | `EXP-056` | `Step 30` CPU `MultiViewProductKernelGP` (composite product kernel + LOO-Ridge prior mean, Lectures 2, 5, 11–12) | `10fold` | **`0.64884`** (`+0.00538` vs Step 15 GP; `9.5%–14.7%` L2 weight on K562/RPE1/HepG2) | Best non-neural pillar (`SUB-045`) |
| 2026-12-12 | `EXP-060..062` | Kaggle GPU `Step 27` (`FitnessMoE4`), `Step 28` (`IterRefiner`), `Step 29` (`FitnessAttnRaw6546`) w/ `by_gene_full` fix | `10fold` | `0.66732` / `0.65387` / `0.66323` (`0.45` loss floor hurt `-0.0025` vs WLS `nc/(nc+30)`, now reverted in code) | Validated (`SUB-042..044`, diagnostic) |
| 2026-12-12 | `EXP-057/058` | **Unified Strictly-In-Curriculum 3-Stage Pipeline** (`Rich L2 0.67420` → `1D u_lm 0.67466` → `Dyn β̂_i XGB 0.67612` + `LGB 0.67605` + `Pure-Pearson MLP 0.67600` / `Beta-Hybrid MLP 0.67664`, OOF↔Test log-z alignment) | `10fold` | **`0.67706`** (`SUB-047`) / **`0.67705`** (`SUB-048`) (`10/10` folds vs S2, zero diffusion) | Bankable strictly-in-curriculum (`SUB-047`, `SUB-048`) |
| 2026-12-12 | `EXP-059` | **12-Model Strictly-In-Curriculum Quad-Family Master** (`50/50 SUB-047 + SUB-048`) | `10fold` | **`0.67717`** (`+0.00300` vs `SUB-040`, `+0.00222` vs `SUB-041`; LB **`0.68194`** `#1` by `+0.00303`!) | **#1 Overall LB (`SUB-049`, Slot 1, Zero Diffusion!)** |
| 2026-12-12 | `EXP-063` | **Clean 6-Pillar Strictly-In-Curriculum Tri-Family** (`Steps 2, 30, 17, 18, 21, 26` — gene-disjoint audit exact `0.67666`!) | `10fold` | **`0.67666`** (`+0.00249` vs `SUB-040`, `+0.00171` vs `SUB-041`, `10/10` folds; LB **`0.68106`**!) | **Clean Report Champion (`SUB-050`, Slot 2, Zero Diffusion!)** |
| 2026-12-04..12 | *Ablations* | Pass-through linear/500 skip (`0.578–0.612`), deep `d=3..4` (`0.630–0.632`), high hidden dropout `0.50–0.60` (`0.614–0.619`), `p_std>0`, MSE Level-2 Ridge, 2-Stage Transductive Smoothing, `corr_500` graph smoothing, multi-PC `K≥2` residual subspace, Per-Line `to_long` GBDT (`0.67495`), Per-Line MLP (`-0.007` RPE1), DeepSets pooling, `depth=5` GBDT (`0.67588`), `0.45` loss floor (`-0.0025` vs `nc/(nc+30)`) | `provided_val / 10fold` | Degraded vs shallow/wide `d=1`, pooled Stage-3, WLS `nc/(nc+30)`, and `K=1` `u_lm` | Dead ends |

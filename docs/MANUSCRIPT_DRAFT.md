# Prior Mismatch and Decoder Miscalibration in Single-Cell Perturbation Foundation Models on African-Ancestry Cohorts: A Preregistered Audit of CellGemma

**Author:** Idris Kulubi  
**Repository:** `https://github.com/IdrisKulubi/cellgemma-ancestry-audit`  
**Model Under Test:** `google/cellgemma-e4b` (pinned revision `6212145e0131d3744171739ea5232afc6aaa7c76`)  
**Preregistration Date:** 2026-12-10 (`PREREGISTRATION.md`, committed prior to analysis)  

---

## Abstract

Single-cell foundation models such as Google's CellGemma (`google/cellgemma-e4b`) predict transcriptional responses to perturbations through a two-stage architecture: a frozen 4.5B-active-parameter language model (Stage 1) predicts ranked differential gene tokens (`+GENE`/`-GENE`) relative to a dataset-wide mean-shift prior (`mean_delta_global.json`), and a lightweight MLP (`ExpressionDecoder`, Stage 2) maps those tokens onto continuous log-fold changes. Because the mean-shift prior and decoder are fitted on predominantly Western cohorts, two foundational questions remain unmeasured: (1) how much predictive signal Stage 1 adds over its own prior, and (2) whether performance degrades on African-ancestry donor cohorts with distinct baseline immune states.

We present a preregistered, strictly platform-matched (10x Genomics Chromium 3') five-arm audit comparing Burkina Faso pediatric PBMCs (126 donors, 63,422 mapped cells; `GSE273781`, `GSE273785`) against OneK1K European PBMCs (981 donors, 1,196,362 mapped cells) and CellGemma's platform-matched Western `dong` PBMC reference (`10.5061/dryad.4xgxd25g1`). First, before any perturbation is applied, African PBMC baselines diverge substantially from Western top-1,000 `Source:` cell sentences—most sharply in myeloid and innate lineages (`CD14_Mono` donor Jaccard = 0.535, 95% CI 0.528–0.543; `DC` = 0.451; `gdT` = 0.520)—accompanied by strong baseline `TNFA_SIGNALING_VIA_NFKB` (+0.543) and `INTERFERON_GAMMA_RESPONSE` (+0.223) elevation and `OXIDATIVE_PHOSPHORYLATION` suppression (−0.090) in `CD14_Mono`. Second, across 302 donor-grouped 5-fold CV runs without GPU inference, a fold-isolated African prior (`B0`) outperforms the shipped Western `dong` prior (`A0`) by +0.0925 Pearson Δ ($p < 10^{-4}$) and 3.5× Top-50 DEG Precision@50 (0.060 → 0.208). Third, across 14 paired African Stage 1 runs (`CD14_Mono` all 5 folds + `CD4_T` 3 folds, $N = 5$ stochastic draws per prompt), frozen Stage 1 adds significant Pearson Δ (+0.0788, Holm $p = 0.0216$) and Precision@50 (+0.0754, Holm $p = 0.0016$) over the Western prior (**H1**), yet the uncalibrated Western Stage 2 decoder catastrophically inflates squared error (Normalised Signal Recovery `NSR = −2.2739`, vs. `+0.3572` on a Western `Dong` probe). Swapping the prior alone (**H2**, Arm B) fails to fix magnitude blowup (`NSR = −2.4234`) and degrades Precision@50 (−0.0289, Holm $p = 0.0190$). Retraining only the tiny `[32, 32, 32]` Stage 2 `ExpressionDecoder` out-of-fold on CPU (**H3**, Arm C `AfriDecoder`) decisively rescues NSR (+2.4397, Holm $p < 0.0001$, flipping to `+0.0162 > 0`), more than doubles Precision@50 (+0.1446, Holm $p < 0.0001$), improves sign accuracy (+0.0075, Holm $p = 0.0018$), and increases 5-seed rank stability 4.5-fold (0.169 → 0.766). We release our reproducible audit framework, `afriperturb` CLI, and calibrated `afri_pbmc_malaria` decoder checkpoint under the MIT license.

---

## 1. Introduction

Foundation models for single-cell perturbation prediction promise *in silico* screening of drugs, cytokines, and genetic perturbations across human tissues. Yet African populations—who harbor the greatest human genetic diversity and experience distinct endemic pathogen landscapes (*Plasmodium falciparum*, HIV, tuberculosis, helminths)—remain severely underrepresented in single-cell reference atlases and perturbation screens.

Google's `google/cellgemma-e4b` introduces a two-stage residual architecture:
$$\text{Control Cell } (x_{\text{ctrl}}) \xrightarrow{+\mu_{\text{global}}} \text{Mean-Shifted Baseline } (b) \xrightarrow{\text{Stage 1 LLM}} \text{Ranked DEGs } (+G_i, -G_j) \xrightarrow{\text{Stage 2 MLP}} \hat{\Delta}_{\text{res}}$$
where $b = \max(0, x_{\text{ctrl}} + \mu_{\text{global}})$. Critically, the dataset-wide mean-shift prior $\mu_{\text{global}}$ enters **both** the Stage 1 prompt (`Mean Global prediction:`, top-1,000 genes of $b$) and the Stage 2 `ExpressionDecoder` baseline. Consequently, the prior carries an unknown fraction of predictive performance by construction, and an out-of-population prior can distort both stages simultaneously.

We designed a preregistered five-arm audit (`PREREGISTRATION.md`) to separate three distinct mechanisms on African-ancestry PBMCs:
1. **Top-1,000 `Source:` truncation drift:** Chronic or seasonal pathogen exposure elevates baseline interferon-stimulated and NF-κB transcripts, displacing lower-abundance regulatory genes from the 1,000-gene prompt window.
2. **Prior mismatch (`mean_delta_global.json`):** Adding a Western mean-shift vector to an already immune-activated African baseline overshoots biological expression ceilings, inducing spurious negative Stage 1 residuals.
3. **Stage 2 `ExpressionDecoder` magnitude miscalibration:** Mapping discrete token ranks to continuous `log1p-CP10K` deltas via a Western-fitted MLP distorts residual scales across cohorts.

---

## 2. Methods

### 2.1 Gate 0: Byte-Identical Model-Card Verification
Prior independent re-measurements of CellGemma traced multiple retractions to subtle prompt-wrapping errors. Before running any biological analysis, we implemented `scripts/00_verify_reproduction.py` at pinned commit `6212145e0131d3744171739ea5232afc6aaa7c76` across four stages (`prompt`, `tokenizer`, `decoder`, `generate`). Both model-card worked examples (Panobinostat/`tahoe`, MYC knockdown/`k562`) passed byte-identity checks against verbatim card reference code, confirmed all 1,000 `Source:` genes are single tokens within the 16,384-token context, verified that shipped decoders have `input_dim = 12` and `hidden_dims = [32, 32, 32]`, confirmed empty Stage 1 outputs reconstruct $b$ exactly (defining prior-only arms `A0`/`B0`), and generated 0 unsigned/malformed tokens across 10 GPU draws on Kaggle `GPU T4 x2`.

### 2.2 Cohort Selection and Confound Control
Per `PREREGISTRATION.md` Section 8, primary contrasts require **strictly matched sequencing chemistry** and **≥ 20 donors per condition per cell type**:
- **Primary African Cohort:** Burkina Faso pediatric PBMCs (`PMC11947175`, GEO `GSE273781` Batch 1 + `GSE273785` Batch 2, Zenodo `10.5281/zenodo.14719257`, Seurat `@meta.data` from `MoFu_unfiltered.RDS`; 126 children: 58 Fulani, 68 Mossi; 87 *P. falciparum*-infected `Inf`, 39 uninfected `NI`; 64,922 QC-filtered singlets; **10x Genomics Chromium 3'**).
- **Primary Western Baseline (Work Package 1):** OneK1K European-ancestry PBMCs (CZ CELLxGENE `dde06e0f-ab3b-46be-96a2-a8082383c4a1`; 981 donors, 1,248,980 cells; **10x Genomics Chromium 3'**; Azimuth L2 `predicted.celltype.l2`).
- **Primary Western Reference Decoder & Probe (Work Package 2):** Dong et al. PBMC cytokine screen (`10.5061/dryad.4xgxd25g1`, CellGemma `dong` decoder; **10x Genomics Chromium**; 14,458 / 14,985 genes overlapping Burkina Faso).
- **Excluded / Exploratory Cohorts:** Parse 10M (Parse Evercode ≠ 10x Chromium), South Africa FRESH (Seq-Well, 4 donors), and Ethiopia HIV/Leishmania (2 donors/group) were excluded from primary contrasts to prevent platform and sample-size confounding.

### 2.3 Five-Arm Experimental Design & Statistical Procedure
Stage 1 weights were kept **frozen** throughout. Five arms were evaluated under strictly donor-grouped 5-fold cross-validation (`splits.donor_grouped_kfold`, enforced via `splits.check_no_donor_leak`):
- **A0:** No Stage 1, Western `dong` prior, Western `dong` decoder (zero-GPU bar).
- **A:** Frozen Stage 1, Western `dong` prior, Western `dong` decoder (published setting).
- **B0:** No Stage 1, fold-isolated African prior (recomputed strictly from training donors), Western decoder.
- **B:** Frozen Stage 1 (regenerated under fold-isolated African prior prompts), African prior, Western decoder.
- **C (`AfriDecoder`):** Frozen Stage 1, African prior, Stage 2 `[32, 32, 32]` `ExpressionDecoder` retrained strictly out-of-fold on CPU (200 epochs, AdamW, Huber loss + 0.1× top-200 DEG cosine similarity loss).

Because Stage 1 samples stochastically at `temperature = 0.7`, we drew $N = 5$ samples per prompt and reported mean metrics plus 5-seed `rank_stability` (mean pairwise top-50 Jaccard). The unit of analysis was the **run** (never the gene); uncertainty was quantified via 10,000-resample paired bootstrap 95% CIs with Holm-Bonferroni correction across the three primary contrasts (`A − A0` [H1], `B − A` [H2], `C − B` [H3]).

---

## 3. Results

### 3.1 Baseline `Source:` Truncation Drift & Pathway Skew (`F001`)
Across 1,259,784 mapped PBMCs (63,422 Burkina Faso; 1,196,362 OneK1K) and 20,701 shared genes, all 8 canonical PBMC lineages cleared the ≥ 20-donor threshold (0 dropped). Top-1,000 `Source:` cell sentences diverged sharply between cohorts, with the strongest drift in myeloid and innate lineages (`DC` donor Jaccard = 0.451 [0.430–0.471]; `gdT` = 0.520 [0.504–0.536]; `CD14_Mono` = 0.535 [0.528–0.543], consensus 0.594, τ = 0.558) relative to adaptive lymphocytes (`CD8_T` = 0.669; `CD4_T` = 0.694) (**Figure 1A**).

Across all 32 preregistered MSigDB Hallmark pathway × cell-type tests (all Holm $p < 0.005$), Burkina Faso `CD14_Mono` exhibited large elevation in `HALLMARK_TNFA_SIGNALING_VIA_NFKB` (+0.543 [+0.512, +0.572], >2.2× Western baseline), `HALLMARK_INTERFERON_GAMMA_RESPONSE` (+0.223 [+0.209, +0.237]), and `HALLMARK_INTERFERON_ALPHA_RESPONSE` (+0.121 [+0.103, +0.139]), paired with significant **suppression** of `HALLMARK_OXIDATIVE_PHOSPHORYLATION` (−0.090 [−0.099, −0.081] in `CD14_Mono`; −0.070 in `DC`), consistent with myeloid inflammatory metabolic reprogramming rather than uniform technical scaling (**Figure 1B**).

**Uninfected-only (`NI`) sensitivity check:** Restricting Burkina Faso strictly to the **39 uninfected (`NI`) children** (still clearing ≥ 20 donors in all 8 lineages; 0 dropped) reproduces the pooled result almost identically: `CD14_Mono` donor Jaccard = **0.539** [0.524–0.553] (vs. 0.535 pooled), `DC` = **0.474** [0.441–0.505], `gdT` = **0.540** [0.517–0.563], `CD4_T` = **0.693** [0.685–0.701]; and in `CD14_Mono`, `TNFA_SIGNALING_VIA_NFKB` remains elevated at **+0.527** [+0.478, +0.577] (Holm $p = 6.2 \times 10^{-24}$), `INTERFERON_GAMMA_RESPONSE` at **+0.219** (Holm $p = 2.7 \times 10^{-23}$), `INTERFERON_ALPHA_RESPONSE` at **+0.131** (Holm $p = 5.6 \times 10^{-12}$), and `OXIDATIVE_PHOSPHORYLATION` remains suppressed at **−0.085** [−0.100, −0.070] (Holm $p = 7.2 \times 10^{-17}$). Thus, baseline immune divergence is **not** driven by active acute parasitemia.

![Figure 1: Baseline Divergence & Hallmark Skew](figures/fig1_baseline_divergence.png)

### 3.2 Zero-GPU Prior-Only Bars (`F002`)
Across all 302 `(NI donor, cell_type)` runs spanning all 8 lineages, the shipped Western `dong` prior (`A0`) exhibited zero correlation with Burkina Faso malaria shifts (`Pearson Δ = −0.0108` [−0.0245, +0.0025]; `Precision@50 = 0.0599` [0.0528, 0.0674]). Substituting a fold-isolated African prior (`B0`, no GPU) increased `Pearson Δ` by **+0.0925** ([+0.0617, +0.1223], $p < 10^{-4}$) and raised Top-50 DEG `Precision@50` **3.5-fold** to **0.2084** (+0.1485 [+0.1333, +0.1643], $p < 10^{-4}$), with the largest lineage gains in `gdT` (+0.1878), `DC` (+0.1226), `CD4_T` (+0.0822), and `NK` (+0.0708) (**Figure 2**).

![Figure 2: Prior-Only Bars A0 vs B0](figures/fig2_prior_only_bars.png)

### 3.3 Five-Arm Evaluation & `AfriDecoder` Rescue (`F004`)
Across 14 paired African runs (140 cached Stage 1 samples: `CD14_Mono` Folds 0–4, $n = 11$; `CD4_T` Folds 0–2, $n = 3$; 0 prompts excluded):
- **H1 (`A − A0`):** Frozen Stage 1 significantly outperformed the Western prior in primary `Pearson Δ` (**+0.0788** [+0.0159, +0.1560], Holm $p = 0.0216$) and `Precision@50` (**+0.0754**, Holm $p = 0.0016$), confirming Stage 1 carries directional signal beyond the Western prior. However, the uncalibrated Western `dong` decoder catastrophically degraded squared error (`NSR = −2.2739` [−3.9007, −1.0712], Holm $p < 0.0001$) and exhibited low 5-seed rank stability (`0.2108`).
- **H2 (`B − A`):** Swapping `mean_delta_global.json` alone while retaining the Western decoder failed to resolve magnitude blowup (`NSR = −2.4234`) and significantly **degraded** `Precision@50` (**−0.0289**, Holm $p = 0.0190$), with `Pearson Δ` unresolved (−0.0626, Holm $p = 0.0560$).
- **H3 (`C − B`, `AfriDecoder`):** Retraining the `[32, 32, 32]` Stage 2 `ExpressionDecoder` out-of-fold on CPU decisively rescued magnitude calibration (**`NSR +2.4397`** [+1.1453, +4.1071], Holm $p < 0.0001$, flipping to `+0.0162 > 0`), more than doubled `Precision@50` (**+0.1446** [+0.1006, +0.1940], Holm $p < 0.0001$; `0.124 → 0.268`), improved sign accuracy (**+0.0075**, Holm $p = 0.0018$), and boosted 5-seed rank stability **4.5-fold** (`0.1686 → 0.7658`) (**Figure 3**).
- **H4 (Exploratory Western `Dong` Probe):** On a platform-matched Western `Dong` PBMC `IFNg` run (`Donor 2 acute`, 5 samples), CellGemma achieved `A − A0 = +0.2474` Pearson Δ (`0.412 → 0.659`, 3.1× larger than African), `Precision@50 = 0.600` (3.9× higher), positive `NSR = +0.3572` (opposite sign to African `−2.274`), and `rank_stability = 0.6319` (3.0× higher).

![Figure 3: Five-Arm Audit & AfriDecoder Rescue](figures/fig3_five_arm_rescue.png)

---

## 4. Discussion & Limitations

Our preregistered audit demonstrates that out-of-the-box CellGemma performance drops sharply on African-ancestry PBMCs—not because Stage 1 is entirely devoid of signal (**H1** is supported on Pearson Δ and Precision@50), but because **Stage 2 decoder magnitude miscalibration** and **prior–baseline mismatch** interact to produce catastrophic squared-error blowup (`NSR = −2.27` to `−2.42`) and unstable top-DEG rankings (`rank_stability = 0.17–0.21`). Crucially, swapping `mean_delta_global.json` alone (**Arm B**) is insufficient and even degrades Top-50 DEG precision unless paired with Stage 2 `ExpressionDecoder` retraining (**Arm C**, `AfriDecoder`). Because the shipped decoder is tiny (`[32, 32, 32]`), local cohort adaptation requires only seconds of CPU time once Stage 1 outputs are cached.

**Honest Limitations:**
1. *Age and infection-domain confounds:* Burkina Faso is a pediatric in vivo malaria cohort whereas OneK1K (adult healthy) and Dong (ex vivo cytokines) differ in age and perturbation modality.
2. *Cross-sectional pairing:* Burkina Faso `NI` and `Inf` donors are distinct individuals rather than longitudinal pre-/post-infection pairs from the same donor.
3. *Token-cap amendment & H4 sample size:* Folds 0–1 of `CD14_Mono` used `MAX_NEW_TOKENS = 8192`, whereas the final 4.5-hour Kaggle quota batch (`CD14_Mono` Folds 2–4, `CD4_T`, `Dong` probe) used `MAX_NEW_TOKENS = 2048`. Expanding `Dong` beyond the single `IFNg` probe ($n = 1$) is required to formally test **H4**.

---

## 5. Code & Artifact Availability

All code, preregistration documents, research logs (`LOG.md`), engineering challenge records (`CHALLENGES.md`), unit tests (54 passing), `afriperturb` CLI, and the calibrated `afri_pbmc_malaria` Stage 2 decoder (`config.json`, `model.safetensors`, `mean_delta_global.json`) are publicly available under the MIT license at `https://github.com/IdrisKulubi/cellgemma-ancestry-audit`.

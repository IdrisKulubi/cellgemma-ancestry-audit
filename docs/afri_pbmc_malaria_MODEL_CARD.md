---
license: mit
base_model: google/cellgemma-e4b
tags:
  - biology
  - single-cell
  - genomics
  - perturbation
  - cellgemma
  - africa
  - malaria
  - pbmc
---

# `afri_pbmc_malaria` — Calibrated Stage 2 `ExpressionDecoder` for `google/cellgemma-e4b`

A lightweight (`input_dim = 12`, `hidden_dims = [32, 32, 32]`) Stage 2 `ExpressionDecoder` and empirical mean-shift prior (`mean_delta_global.json`, 14,458 genes) calibrated on African-ancestry pediatric PBMCs (*Plasmodium falciparum* malaria cohort, Burkina Faso, 10x Genomics Chromium 3') as part of the preregistered [**cellgemma-ancestry-audit**](https://github.com/IdrisKulubi/cellgemma-ancestry-audit) benchmark.

Stage 1 (`google/cellgemma-e4b` @ `6212145e0131d3744171739ea5232afc6aaa7c76`) is kept **completely frozen**; only the mean-shift prior and the tiny Stage 2 MLP decoder are adapted.

## Files

- `config.json` — Exact shipped `ExpressionDecoder` architecture (`input_dim: 12`, `hidden_dims: [32, 32, 32]`).
- `model.safetensors` — Retrained Stage 2 decoder weights (Huber loss + auxiliary top-200 DEG cosine similarity, trained out-of-fold with donor-grouped CV).
- `mean_delta_global.json` — Empirical African PBMC malaria mean-shift vector across 14,458 genes overlapping CellGemma's `dong` decoder.

## Quick Usage

Drop-in compatible with `cellgemma_audit.decoder.load_local_decoder()` and DeepMind's `ExpressionDecoder` / `reconstruct()`:

```python
from cellgemma_audit import decoder, prompts

bundle = decoder.load_local_decoder("path/to/afri_pbmc_malaria")
baseline = prompts.mean_shift_baseline(control_expr, genes, bundle.mean_deltas)
pred_expr, pred_lfc = decoder.reconstruct(stage1_text, genes, control_expr, baseline, bundle.model)
```

Or verify locally with the `afriperturb` CLI:

```bash
afriperturb verify --dir results/decoders/afri_pbmc_malaria
```

## Preregistered Evaluation Summary (`F004`, n = 14 Paired Runs: 5-Fold `CD14_Mono` + 3-Fold `CD4_T`)

| Arm | Normalised Signal Recovery (NSR) | Top-50 DEG Precision@50 | Sign Accuracy | 5-Seed Rank Stability |
|---|---|---|---|---|
| `A` (Frozen Stage 1 + Western `dong` prior + Western `dong` decoder) | −2.2739 | 0.1526 | 0.5218 | 0.2108 |
| `B` (Frozen Stage 1 + African prior + Western `dong` decoder) | −2.4234 | 0.1237 | 0.4858 | 0.1686 |
| **`C` (`afri_pbmc_malaria`, Retrained Stage 2 decoder)** | **+0.0162** | **0.2683** | **0.4934** | **0.7658** |
| **Contrast `C − B` (Holm-corrected paired bootstrap)** | **+2.4397** ($p < 0.0001$) | **+0.1446** ($p < 0.0001$) | **+0.0075** ($p = 0.0018$) | **4.5× gain** |

## Scope & Limitations

- **Assay specificity:** Trained strictly on **10x Genomics Chromium 3'** PBMCs (`log1p-CP10K` pseudobulked counts). Do not transfer blindly to other chemistries (e.g., Parse Evercode or Seq-Well) without recalibrating.
- **Cohort scope:** Fitted on cross-sectional pediatric Burkina Faso cohorts (`GSE273781`, `GSE273785`, Zenodo `10.5281/zenodo.14719257`; Fulani and Mossi children, infected vs. uninfected).
- **Primary mechanism:** Rescues catastrophic squared-error blowup (`NSR`), Top-50 DEG recovery, sign accuracy, and stochastic sampling stability by damping miscalibrated residual magnitudes from frozen Stage 1.

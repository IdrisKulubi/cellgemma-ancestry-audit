# F003 — Retraining the Stage 2 `ExpressionDecoder` (Arm C) rescues catastrophic Western decoder magnitude miscalibration on African `CD14_Mono` (interim 2-fold result, n = 8 runs)

- **Status:** active (interim — 2 of 5 folds completed; will be updated/superseded once all 5 folds + `CD4_T` + `Dong` `H4` finish)
- **Type:** preregistered (H1, H2, H3 on `CD14_Mono`, interim n = 8 paired runs)
- **Script:** `scripts/run_cd14_five_arms.py` and `scripts/04_report.py`
- **Model revision:** `google/cellgemma-e4b` @ `6212145e0131d3744171739ea5232afc6aaa7c76` (`dong` decoder `[32, 32, 32]`)
- **Data:** Burkina Faso Malaria PBMCs (`GSE273781` + `GSE273785` + Zenodo `10.5281/zenodo.14719257` + `MoFu_unfiltered.RDS`), `CD14_Mono`, 8 paired `NI → Inf` runs across Folds 0 & 1 (4 donors/fold, 80 Stage 1 samples at `temperature = 0.7`, `N = 5` samples/prompt, 0/98 prompts excluded)
- **Date:** 2026-12-18

## Claim

On held-out Burkina Faso `CD14_Mono` runs (Folds 0 & 1, n = 8), the shipped Western `dong` Stage 2 decoder severely over-predicts residual magnitudes—driving Normalised Signal Recovery (NSR) to **−3.28** (Arm A) and **−3.60** (Arm B)—and swapping the mean-shift prior alone (Arm B) does not fix this; retraining the `[32, 32, 32]` Stage 2 `ExpressionDecoder` out-of-fold on African donors (Arm C) decisively rescues NSR (**+3.62**, Holm $p < 0.0001$), more than doubles Top-50 DEG Precision@50 (**+0.140**, Holm $p < 0.0001$), improves sign accuracy (**+0.013**, Holm $p < 0.0001$), and increases 5-seed rank stability 5-fold (0.151 → 0.753), while primary Pearson Δ contrasts remain `"no resolution"` at n = 8.

## Number

### Per-Arm Summary (8 Paired `CD14_Mono` Runs, Bootstrap 95% CI over Runs)

| Arm | Pearson Δ (95% CI) | Sign Accuracy (95% CI) | Precision@50 (95% CI) | Normalised Signal Recovery (95% CI) | Rank Stability (95% CI) |
|-----|--------------------|------------------------|-----------------------|-------------------------------------|-------------------------|
| `A0` (Western prior only) | −0.0101 (−0.1429 to +0.1065) | 0.5143 (0.4904 to 0.5380) | 0.0950 (0.0525 to 0.1500) | 0.0000 | — |
| `A` (Stage 1 + Western prior + Western decoder) | **+0.0998** (+0.0733 to +0.1247) | 0.5122 (0.4950 to 0.5288) | 0.1575 (0.1230 to 0.1910) | **−3.2777** (−5.6493 to −1.3691) | 0.1809 (0.1400 to 0.2183) |
| `B0` (African prior only) | −0.0227 (−0.2372 to +0.2237) | 0.4974 (0.4639 to 0.5346) | **0.2725** (0.2225 to 0.3225) | 0.0000 | — |
| `B` (Stage 1 + African prior + Western decoder) | +0.0760 (+0.0224 to +0.1365) | 0.5001 (0.4713 to 0.5312) | 0.1200 (0.1090 to 0.1320) | **−3.6020** (−6.1953 to −1.5342) | 0.1514 (0.1120 to 0.2013) |
| `C` (Stage 1 + African prior + **Retrained decoder**) | +0.0207 (−0.1795 to +0.2458) | 0.5135 (0.4852 to 0.5443) | **0.2595** (0.2190 to 0.3015) | **+0.0176** (+0.0090 to +0.0261) | **0.7525** (0.7298 to 0.7748) |

### Preregistered Contrasts (Paired Bootstrap + Holm Correction across 3 Contrasts per Metric)

| Metric | Contrast | Diff (95% CI) | Raw p | Holm p | Verdict |
|--------|----------|---------------|-------|--------|---------|
| `pearson_delta` (primary) | `A − A0` (H1) | +0.1100 (+0.0137 to +0.2228) | 0.0180 | 0.0540 | **no resolution** |
| `pearson_delta` (primary) | `B − A` (H2)  | −0.0238 (−0.0895 to +0.0466) | 0.4938 | 0.9876 | **no resolution** |
| `pearson_delta` (primary) | `C − B` (H3)  | −0.0554 (−0.2126 to +0.1166) | 0.5060 | 0.9876 | **no resolution** |
| `normalised_signal_recovery` | `A − A0` (H1) | **−3.2777** (−5.6280 to −1.3603) | < 0.0001 | < 0.0001 | **supported (worse than prior)** |
| `normalised_signal_recovery` | `B − A` (H2)  | −0.3243 (−2.0770 to +1.7622) | 0.6956 | 0.6956 | **no resolution** |
| `normalised_signal_recovery` | `C − B` (H3)  | **+3.6195** (+1.6096 to +6.2155) | < 0.0001 | < 0.0001 | **supported** |
| `precision_at_50` | `A − A0` (H1) | +0.0625 (−0.0045 to +0.1255) | 0.0666 | 0.0666 | **no resolution** |
| `precision_at_50` | `B − A` (H2)  | **−0.0375** (−0.0720 to −0.0050) | 0.0214 | 0.0428 | **supported (worse)** |
| `precision_at_50` | `C − B` (H3)  | **+0.1395** (+0.0910 to +0.1910) | < 0.0001 | < 0.0001 | **supported** |
| `sign_accuracy` | `A − A0` (H1) | −0.0021 (−0.0090 to +0.0049) | 0.5458 | 1.0000 | **no resolution** |
| `sign_accuracy` | `B − A` (H2)  | −0.0121 (−0.0566 to +0.0324) | 0.6086 | 1.0000 | **no resolution** |
| `sign_accuracy` | `C − B` (H3)  | **+0.0134** (+0.0104 to +0.0162) | < 0.0001 | < 0.0001 | **supported** |

- **Preregistration diagnostics:** 0 / 98 prompts excluded for validation failure; 0 cell types dropped (< 20 donors/condition).

## How to reproduce

```bash
python scripts/run_cd14_five_arms.py
python scripts/04_report.py --metrics results/arms/cd14_five_arms.parquet
```

## What this does not show

1. **Interim sample size (n = 8 runs, 2 of 5 folds, `CD14_Mono` only).** The primary `pearson_delta` contrast `A − A0` (+0.110, raw $p = 0.018$, Holm $p = 0.054$) sits right on the significance boundary and is reported strictly as `"no resolution"` until Folds 2–4 and `CD4_T` complete on Kaggle.
2. **Mechanism of Arm C's gain.** Arm C achieves `NSR = +0.0176` (+0.0090 to +0.0261) and `rank_stability = 0.753` largely by shrinking noisy Stage 1 residual magnitudes back toward the fold-isolated African prior (`B0`), rather than by unlocking large new Pearson Δ correlation (+0.021 vs. +0.076 in Arm B). Whether Arm C outperforms `B0` in Pearson Δ across all 5 folds (and across `CD4_T`) remains open.
3. **H4 (Western comparison) is pending.** The 18 Western `dong` cytokine prompts in `prompts.parquet` have not yet been generated on Kaggle.

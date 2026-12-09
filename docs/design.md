# Design

## Why five arms and not three

An earlier version of this plan had three: zero-shot Western, prior-shifted, and a fully
retrained decoder. Those answer "does calibration help". They do not answer the question a
reader asks first, which is whether the model was contributing anything to calibrate.

That question is live. An independent re-measurement of CellGemma reports that on K562, the
emitted sign agreed with reality 86.4% of the time while the decoder's own `mean_delta_global`
prior, with no model involved, got 88.0% — and that with the run as the unit of analysis the
prior was ahead by 2.19 points (95% CI 1.08 to 3.34). The same work found rank position in the
emitted list moved the output 17–23 times more than the baseline cell did, and that chemical
structure correlated with output at rho = +0.008.

Read the caveats as carefully as the headline. That author scopes everything to one model
revision and a specific set of datasets, states plainly that the work is not a verdict on the
approach, and retracted several of their own claims after discovering that prompts had not
been wrapped as the model card requires. It is one person's analysis, not a replication effort.

But it points at something structural. CellGemma's design hands the dataset-wide mean shift to
the model as prompt input and asks only for the residual. The prior is therefore doing some
share of the work *by construction*. How large that share is, and whether it varies by
population, is unmeasured — and measuring it costs almost nothing, because the prior-only arms
need no GPU.

## The arms

| Arm | Stage 1 | Prior | Decoder | Purpose |
|-----|---------|-------|---------|---------|
| A   | frozen  | Western | Western | the published setting |
| A0  | off     | Western | Western | the bar to beat |
| B   | frozen  | African | Western | isolates prior mismatch |
| B0  | off     | African | Western | recalibrated bar |
| C   | frozen  | African | retrained | full Stage 2 adaptation |

## The contrasts

- **A − A0.** Does Stage 1 add signal over its own prior on this data? If the interval crosses
  zero, that is the headline, and it is a larger result than anything about calibration.
- **B − A.** How much of the cross-ancestry error is pure prior mismatch, everything else fixed?
- **C − B.** Does retraining the decoder add anything beyond fixing the prior? A null here is
  good news: it makes the fix cheaper and more portable.

## Confound control

Ancestry, sequencing platform, tissue handling and infection status co-vary across the cohorts
available for this work. The FRESH acute HIV scRNA-seq data, for instance, covers four
participants and was generated on Seq-Well, while most comparison cohorts use 10x Chromium —
so any difference measured between them confounds ancestry with platform, and the model card
already warns that decoders do not transfer across assays with different normalisation or
sequencing technology.

The rule, preregistered: a cohort pair used for a primary contrast must differ in ancestry
alone. Pairs differing in both are either excluded or reported as explicitly exploratory.

## Leakage control

Donor-grouped K-fold, never random cell splits, and the African prior recomputed inside each
fold from training donors only. Both rules are enforced in code rather than by convention —
see `splits.check_no_donor_leak` and `splits.fold_isolated_mean_shift`.

## Sampling

Stage 1 generates at temperature 0.7. One cached run is one draw from a distribution, so five
samples per prompt are generated and rank stability is reported alongside every metric. Without
that, sampling noise is indistinguishable from a calibration effect.

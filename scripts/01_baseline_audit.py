"""Baseline audit: how far do African-ancestry baselines sit from the Western training prior?

No GPU. No Stage 1. No decoder. This runs before anything else because it is a complete,
self-contained, publishable result on its own, and it is the best evidence for whether the
rest of the project is worth doing.

Three measurements, all preregistered:
  1. Top-1,000 cell-sentence overlap between African and Western donors, matched by cell type:
     Jaccard similarity and Kendall's tau on the ranks.
  2. MSigDB Hallmark pathway skew, with Interferon Alpha/Gamma Response, TNF-alpha Signalling
     via NF-kB and Oxidative Phosphorylation named in advance.
  3. Donor counts per cell type per condition, to apply the inclusion threshold.

If (1) shows large divergence, the prior is being added to a baseline it does not describe,
and the rest of the project has a mechanism to point at. If it shows none, say so — that is
a reassuring finding and it is worth publishing on its own.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from cellgemma_audit import config, preprocess  # noqa: E402

# TODO(implement):
#   - load the Burkina Faso cohort (126 donors, Fulani and Mossi, infected and uninfected)
#   - load the platform-matched Western comparison
#   - harmonise QC, mitochondrial filtering, log1p-CP10K normalisation. Record every choice.
#   - pseudobulk by (donor, cell_type)
#   - preprocess.donor_counts -> apply config.MIN_DONORS_PER_CONDITION, report drops
#   - per matched cell type: Jaccard + Kendall tau on the top-1,000 lists
#   - Hallmark enrichment difference
#   - write findings/F001_baseline_divergence.md from findings/TEMPLATE.md

if __name__ == "__main__":
    raise SystemExit("Not implemented yet. See the TODO block — this is the first real step.")

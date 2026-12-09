"""Run all five arms off the Stage 1 cache. CPU only.

Per fold, in this order, every time:
    fold = next(donor_grouped_kfold(donors, k=config.N_FOLDS))
    check_no_donor_leak(fold)
    african_prior = fold_isolated_mean_shift(perturbed, control, fold.train_idx)
    ...

The prior is recomputed inside the fold from training donors only. A prior fitted on all
donors has seen the test set, and Arm B then measures nothing at all.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from cellgemma_audit import config, decoder, metrics, splits  # noqa: E402
from cellgemma_audit.arms import ARMS  # noqa: E402

# TODO(implement): for each fold, for each arm in ARMS, produce per-run metric values and
# write a tidy frame: run_id, fold, arm, metric, value. One row per run per arm per metric,
# aligned on run_id so contrasts in 04 can be paired.

if __name__ == "__main__":
    raise SystemExit("Not implemented yet.")

"""Tables, intervals and figures.

Reports, for each of the three preregistered contrasts: the paired difference, its bootstrap
95% CI, a p-value, and the Holm-corrected p across the three. A contrast whose interval
crosses zero is reported as "no resolution" — never as a null result and never as a trend.

Also reports, because the preregistration requires it:
  - rank stability across samples,
  - number of prompts excluded for failing validation,
  - cell types dropped for falling under the donor threshold.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from cellgemma_audit import metrics  # noqa: E402
from cellgemma_audit.arms import CONTRASTS  # noqa: E402

# TODO(implement): load the tidy frame from 03, pair runs by run_id, call
# metrics.paired_bootstrap per contrast, metrics.holm over the three p-values, write
# findings/ entries and results/tables.

if __name__ == "__main__":
    raise SystemExit("Not implemented yet.")

"""The only GPU step: generate and cache Stage 1 outputs.

Generation is autoregressive and is the sole compute-heavy part of the project. Cache the
+GENE / -GENE sequences to Parquet or JSONL once, and every decoder ablation, loss experiment
and fold afterwards runs on CPU in seconds.

Two things not to get wrong:

  - Sampling. Temperature is 0.7, so one run is one draw. Generate config.N_SAMPLES_PER_PROMPT
    samples per prompt and keep them all. Rank stability across samples goes in the report;
    without it you cannot tell a calibration effect from sampling noise.
  - Validation. Call prompts.validate_prompt on every prompt before generating, count the
    failures, and record the count. The preregistration excludes failed prompts and requires
    reporting how many there were.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from cellgemma_audit import config, prompts  # noqa: E402

# TODO(implement): build prompts, validate, generate N samples each, write cache with columns:
#   run_id, donor, cell_type, condition, perturbation, sample_idx, up_genes, down_genes,
#   model_revision, prompt_sha256
# Store prompt_sha256 so a later reader can prove which prompt produced which output.

if __name__ == "__main__":
    raise SystemExit("Not implemented yet. Gate 0 must pass first.")

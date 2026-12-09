"""Gate 0: reproduce the model card's own worked examples. Nothing proceeds until this passes.

Four of the retractions in the independent re-measurement of CellGemma traced to one cause:
prompts not wrapped as the model card requires. The model will generate plausible output from
a malformed prompt rather than failing, so a passing pipeline proves nothing on its own. This
script is the only thing standing between you and a month of confidently wrong numbers.

The card documents two worked examples:
  1. Panobinostat, a small-molecule perturbation, on the `tahoe` decoder.
  2. MYC knockdown on `k562`.

Steps:
  1. Pin the model revision in config.MODEL_REVISION.
  2. Paste the template verbatim into prompts.PREAMBLE.
  3. Run this. It rebuilds each example's prompt with our own code and checks it matches the
     card's, then generates and checks the output is sane.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

from cellgemma_audit import config, prompts  # noqa: E402


def main() -> int:
    failures = []

    if prompts.PREAMBLE is None:
        failures.append(
            "prompts.PREAMBLE is unset. Copy the template verbatim from the model card."
        )
    if "TODO" in config.MODEL_REVISION:
        failures.append(
            "config.MODEL_REVISION is unset. Pin the exact commit SHA — results are scoped "
            "to a revision, and 'main' is not a revision."
        )

    # TODO(implement): for each card example,
    #   a) build the prompt with prompts.build_prompt using the card's inputs,
    #   b) assert it is byte-identical to the prompt printed in the card,
    #   c) generate at config.TEMPERATURE / config.MAX_NEW_TOKENS,
    #   d) assert the output parses into +GENE / -GENE tokens,
    #   e) assert the decoded values are in the same range as the card's.
    #
    # Step (b) is the one that matters. If you only check (c)-(e) you are testing that the
    # model produces output, not that you asked it the right question.

    if failures:
        print("GATE 0 FAILED\n")
        for f in failures:
            print(f"  - {f}")
        print("\nDo not run any other script until this passes.")
        return 1

    print("Gate 0 passed. Record the model revision and the date in LOG.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

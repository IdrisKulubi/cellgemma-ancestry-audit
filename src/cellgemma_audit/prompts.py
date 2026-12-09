"""Prompt construction.

READ THIS BEFORE EDITING.

Malformed prompts are the single documented cause of wrong results with this model. Four of the
retractions in the independent re-measurement of CellGemma traced to prompts not wrapped as the
model card requires, and one 112-run batch had to be flagged entirely for the same reason.
The model is non-conversational: it expects the exact training template, and it will happily
generate plausible-looking output from a malformed prompt rather than failing.

So this module does not guess. `PREAMBLE` is deliberately left unset. Copy the template verbatim
from the model card at https://huggingface.co/google/cellgemma-e4b, paste it below, and then run
`scripts/00_verify_reproduction.py`, which checks that your constructed prompt reproduces the
card's own worked examples. Nothing downstream is meaningful until that passes.

Documented structure, in order:
    <preamble>
    <perturbation description>
    Source: <top-1000 expressed genes of the baseline cell, ranked>
    Mean Global prediction: <ranked gene list from the dataset-wide mean shift>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

__all__ = ["PREAMBLE", "SOURCE_HEADER", "MEAN_GLOBAL_HEADER", "Prompt", "build_prompt", "validate_prompt"]

# TODO(verify): paste verbatim from the model card. Do not paraphrase, do not reflow whitespace.
PREAMBLE: str | None = None

# These two headers are documented. Confirm the exact spelling and punctuation against the card
# as well — a missing colon is the kind of thing that silently degrades output.
SOURCE_HEADER = "Source:"
MEAN_GLOBAL_HEADER = "Mean Global prediction:"


@dataclass(frozen=True)
class Prompt:
    text: str
    n_source_genes: int
    n_mean_global_genes: int
    perturbation: str

    def __str__(self) -> str:
        return self.text


def build_prompt(
    *,
    perturbation: str,
    source_genes: Sequence[str],
    mean_global_genes: Sequence[str],
) -> Prompt:
    """Assemble one prompt.

    `source_genes` is the baseline cell as a ranked list of its most-expressed genes, highest
    first, already pseudobulked and normalised — see `preprocess.cell_sentence`.
    `mean_global_genes` is the ranked gene list from the mean shift belonging to the decoder
    you are going to use. Mixing a prior from one decoder with another decoder is a silent
    error; `decoder.load_decoder` returns them together for that reason.
    """
    if PREAMBLE is None:
        raise RuntimeError(
            "prompts.PREAMBLE is unset. Copy the template verbatim from the model card "
            "before building any prompt, then run scripts/00_verify_reproduction.py."
        )
    if not source_genes:
        raise ValueError("empty source cell sentence")
    if not mean_global_genes:
        raise ValueError("empty mean-global gene list")

    text = (
        f"{PREAMBLE}\n"
        f"{perturbation}\n"
        f"{SOURCE_HEADER} {' '.join(source_genes)}\n"
        f"{MEAN_GLOBAL_HEADER} {' '.join(mean_global_genes)}"
    )
    return Prompt(
        text=text,
        n_source_genes=len(source_genes),
        n_mean_global_genes=len(mean_global_genes),
        perturbation=perturbation,
    )


def validate_prompt(prompt: Prompt | str) -> None:
    """Cheap structural checks. Raises on anything that looks malformed.

    Call this on every prompt before generation and count the failures. The preregistration
    excludes runs whose prompt does not validate, and requires reporting how many there were.

    This cannot tell you the template is correct — only `00_verify_reproduction.py` can do that.
    """
    text = prompt.text if isinstance(prompt, Prompt) else prompt
    if PREAMBLE is None:
        raise RuntimeError("prompts.PREAMBLE is unset; cannot validate")
    problems = []
    if not text.startswith(PREAMBLE):
        problems.append("does not begin with the preamble")
    if SOURCE_HEADER not in text:
        problems.append(f"missing {SOURCE_HEADER!r}")
    if MEAN_GLOBAL_HEADER not in text:
        problems.append(f"missing {MEAN_GLOBAL_HEADER!r}")
    if text.index(SOURCE_HEADER) > text.index(MEAN_GLOBAL_HEADER):
        problems.append("sections out of order")
    if problems:
        raise ValueError("malformed prompt: " + "; ".join(problems))

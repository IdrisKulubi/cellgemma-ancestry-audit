"""Turning an AnnData object into something CellGemma will accept.

This is the step that will take most of the project's time, and the step where a silent
mistake is most likely. CellGemma represents a cell as a ranked list of its top-1,000
expressed genes after: pseudobulking, restriction to protein-coding genes, library-size
normalisation, and log1p.

If your normalisation differs from the decoder's, the decoder is wrong for your data —
that is the documented failure mode this project is about, so be precise here and record
exactly what you did in LOG.md.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["cell_sentence", "pseudobulk", "ranked_genes_from_prior", "donor_counts"]


def cell_sentence(
    expression: np.ndarray, gene_names: Sequence[str], n_top: int = 1000
) -> list[str]:
    """Rank a single normalised expression vector into a cell sentence, highest first.

    `expression` must already be pseudobulked, protein-coding-subset, library-size normalised
    and log1p transformed. This function does not do any of that — it only ranks, so that the
    normalisation decisions stay visible in your pipeline rather than hidden in here.
    """
    expression = np.asarray(expression, dtype=float)
    gene_names = list(gene_names)
    if expression.shape[0] != len(gene_names):
        raise ValueError(f"{expression.shape[0]} values vs {len(gene_names)} gene names")
    n_top = min(n_top, expression.size)
    order = np.argsort(expression)[::-1][:n_top]
    return [gene_names[i] for i in order]


def pseudobulk(counts: np.ndarray, groups: Sequence) -> tuple[np.ndarray, list]:
    """Sum counts within each group, returning (n_groups, n_genes) and the group labels.

    Group by donor and cell type together — pseudobulking across cell types averages away
    the thing you are trying to measure.

    Normalisation is deliberately NOT applied here. Do it explicitly afterwards so the choice
    appears in your script and in your log.
    """
    counts = np.asarray(counts, dtype=float)
    groups = np.asarray(groups)
    if counts.shape[0] != groups.shape[0]:
        raise ValueError(f"{counts.shape[0]} rows vs {groups.shape[0]} group labels")
    labels = list(dict.fromkeys(groups.tolist()))  # preserve first-seen order
    out = np.zeros((len(labels), counts.shape[1]), dtype=float)
    for i, lab in enumerate(labels):
        out[i] = counts[groups == lab].sum(axis=0)
    return out, labels


def ranked_genes_from_prior(
    mean_deltas: dict[str, float], n_top: int | None = None
) -> list[str]:
    """Rank a mean-shift prior into the gene list the prompt's Mean Global section needs.

    Ranks by absolute shift, largest first, so both strong up- and down-shifts appear.

    TODO(verify): confirm against the model card whether the Mean Global section expects
    signed-ranked genes, magnitude-ranked genes, or sign-prefixed tokens. Getting this wrong
    produces a prompt that looks right and is not — check it in 00_verify_reproduction.py.
    """
    items = sorted(mean_deltas.items(), key=lambda kv: abs(kv[1]), reverse=True)
    if n_top is not None:
        items = items[:n_top]
    return [gene for gene, _ in items]


def donor_counts(donors: Sequence, conditions: Sequence) -> dict[tuple, int]:
    """Unique donors per condition. Use this to apply the preregistered inclusion threshold.

    Returns {(condition,): n_unique_donors}. Compare against
    `config.MIN_DONORS_PER_CONDITION` and drop cell types that fall short — then report
    which ones you dropped.
    """
    donors = np.asarray(donors)
    conditions = np.asarray(conditions)
    return {
        (c,): int(np.unique(donors[conditions == c]).size)
        for c in np.unique(conditions)
    }

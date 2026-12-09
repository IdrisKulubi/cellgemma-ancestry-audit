"""Stage 2: the ExpressionDecoder, and the mean-shift prior that travels with it.

`ExpressionDecoder`, `load_decoder`, `parse_genes` and `reconstruct` are adapted from the
google/cellgemma-e4b model card (Apache 2.0) with one deliberate change: every Hub download is
pinned to `config.MODEL_REVISION`, because results are scoped to one revision. Behaviour is
otherwise identical; `scripts/00_verify_reproduction.py` checks that.

Facts from the card that this module depends on:

- `decoders/<name>/` holds `config.json` (`input_dim`, `hidden_dims`), `model.safetensors` and
  `mean_delta_global.json`. Hidden widths come from `config.json`; never hardcode them.
- Per-gene features are `[is_up, rank, len(up), len(down)]` plus an 8-wide task one-hot, 12 in
  total. The inference task one-hot is `[0]*7 + [1]` ("mean_global residual task").
- The second input is the **mean-shift baseline** at that gene, `max(0, control + mean_delta)`,
  not the raw control expression — despite the forward argument being called
  `control_expression`. It is concatenated inside the forward pass, hence BatchNorm1d(input_dim + 1).
- The decoder predicts a residual for listed genes only; every other gene keeps the baseline.

Decoders do not transfer across assays with different normalisation or sequencing technology.
That constraint is the premise of this whole study, not an inconvenience to work around.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from . import config
from .decoder_io import hf_file, load_hf_json

__all__ = [
    "N_TASKS",
    "MEAN_GLOBAL_TASK",
    "ExpressionDecoder",
    "DecoderBundle",
    "load_hf_json",
    "load_decoder",
    "build_decoder",
    "parse_genes",
    "decoder_features",
    "reconstruct",
    "train_decoder",
]

N_TASKS = 8
MEAN_GLOBAL_TASK = [0.0] * 7 + [1.0]  # from the card; the only task used at inference


class ExpressionDecoder(nn.Module):
    """MLP decoder that predicts the expression change relative to baseline. Verbatim from the card.

    The raw output goes through an ELU-like activation scaled by the baseline expression, which
    keeps negative deltas above -baseline, so baseline + delta is never negative.
    """

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


@dataclass
class DecoderBundle:
    """A decoder and the prior it belongs to. Always keep them together."""

    name: str
    model: ExpressionDecoder
    mean_deltas: dict[str, float]
    config: dict[str, Any]

    @property
    def hidden_dims(self) -> list[int]:
        return list(self.config["hidden_dims"])

    @property
    def input_dim(self) -> int:
        return int(self.config["input_dim"])


def load_decoder(name: str) -> DecoderBundle:
    """Load a shipped decoder and its prior, at the pinned revision. Mirrors the card's `load_decoder`.

    Keeping model and prior in one object is deliberate: the card says to use the
    `mean_delta_global.json` belonging to the decoder you are using, and the easiest way to
    violate that is to load them separately.
    """
    import safetensors.torch

    if name not in config.ALL_DECODERS:
        raise ValueError(f"unknown decoder {name!r}; shipped: {config.ALL_DECODERS}")
    cfg = load_hf_json(f"decoders/{name}/config.json")
    model = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_file(f"decoders/{name}/model.safetensors")
    model.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = load_hf_json(f"decoders/{name}/mean_delta_global.json")
    return DecoderBundle(name=name, model=model.eval(), mean_deltas=mean_deltas, config=cfg)


def build_decoder(input_dim: int, hidden_dims: list[int]) -> ExpressionDecoder:
    """An untrained decoder with the shipped architecture.

    Arm C is only interpretable if the retrained decoder differs from the shipped one in its
    *weights* and nothing else. Take `input_dim` and `hidden_dims` from the shipped decoder's
    `config.json` (`DecoderBundle.input_dim`, `.hidden_dims`).
    """
    return ExpressionDecoder(input_dim, list(hidden_dims))


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Split Stage 1 output into known up- and down-regulated genes, order kept. Mirrors the card."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def decoder_features(
    up: list[str], down: list[str], gene_to_idx: dict[str, int], baseline: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-gene decoder inputs, in the card's order: all up genes by rank, then all down genes.

    Returns (features [n, 12], baseline_at_gene [n], gene_indices [n]).
    """
    feats, base_vals, idxs = [], [], []
    for is_up, g_list in ((1.0, up), (0.0, down)):
        for rank, g in enumerate(g_list):
            idx = gene_to_idx[g]
            feats.append([is_up, float(rank), float(len(up)), float(len(down))] + MEAN_GLOBAL_TASK)
            base_vals.append(baseline[idx])
            idxs.append(idx)
    return (
        np.asarray(feats, dtype=np.float32).reshape(-1, 4 + N_TASKS),
        np.asarray(base_vals, dtype=np.float32),
        np.asarray(idxs, dtype=np.int64),
    )


def reconstruct(
    text: str,
    genes: list[str],
    control: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray]:
    """(predicted_expr, predicted_lfc) from Stage 1 text. Mirrors the card's `reconstruct`.

    With empty text this returns the baseline unchanged: that is exactly the prior-only arms
    (A0, B0), which is why they need no GPU.
    """
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual = np.zeros_like(baseline)
    if up or down:
        feats, base_vals, idxs = decoder_features(up, down, gene_to_idx, baseline)
        with torch.no_grad():
            deltas = decoder(torch.from_numpy(feats), torch.from_numpy(base_vals))
        residual[idxs] = deltas.cpu().numpy().flatten()
    predicted = baseline + residual
    return predicted, predicted - control


def train_decoder(
    features,
    targets,
    control_expression,
    *,
    hidden_dims: list[int],
    loss: str = "huber",
    epochs: int = 200,
    seed: int = config.SEED,
):
    """Train one Arm-C decoder on a single fold.

    Runs in seconds to minutes on CPU, because Stage 1 outputs are cached before this point.
    Call it strictly inside a fold: `splits.check_no_donor_leak(fold)` first.

    Targets are observed residuals: observed minus the fold's own mean-shift baseline.
    An auxiliary cosine-similarity term over the top-200 DEGs is in the preregistration;
    if you drop it, record that in LOG.md as a deviation.
    """
    raise NotImplementedError("Arm C. Not needed until Gate 0 and the baseline audit pass.")

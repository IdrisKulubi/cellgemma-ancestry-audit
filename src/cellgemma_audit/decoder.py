"""Stage 2: the ExpressionDecoder, and the mean-shift prior that travels with it.

What the model card documents, and this module assumes:

- `decoders/<name>/` holds `config.json`, `model.safetensors` and `mean_delta_global.json`.
- The decoder is a small MLP: `nn.BatchNorm1d(input_dim + 1)`, then Linear/ReLU pairs, then
  `nn.Linear(d, 1)`, with an output using `torch.exp` whose exponent is clamped at 88.0 —
  described in the card as an ELU-like activation scaled by the control expression.
- Per-gene features are `[is_up, rank, len(up), len(down)]` plus an 8-wide task one-hot,
  12 in total. The baseline is NOT one of those twelve: it is passed separately as
  `control_expression` and concatenated inside the forward pass. That is why BatchNorm1d
  takes `input_dim + 1`.
- Hidden widths are NOT published. They come from `config.json` as `hidden_dims`. Never
  hardcode them; an earlier draft of this project's plan asserted [256, 128], which appears
  in no source.

Decoders do not transfer across assays with different normalisation or sequencing technology.
The card gives bulk L1000 versus single-cell Tahoe as the example. That constraint is the
premise of this whole study, not an inconvenience to work around.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["DecoderBundle", "load_decoder", "build_decoder", "train_decoder"]


@dataclass
class DecoderBundle:
    """A decoder and the prior it belongs to. Always keep them together."""

    name: str
    model: Any  # torch.nn.Module
    mean_deltas: dict[str, float]
    config: dict[str, Any]

    @property
    def hidden_dims(self) -> list[int]:
        return list(self.config["hidden_dims"])

    @property
    def gene_order(self) -> list[str]:
        """Gene order as given by the prior's key order. The decoder's output is aligned to it."""
        return list(self.mean_deltas.keys())


def load_decoder(name: str) -> DecoderBundle:
    """Load a shipped decoder and its prior from the Hub.

    TODO(verify): the model card defines `load_decoder(name: str)` and downloads
    `decoders/{name}/config.json`, `model.safetensors` and `mean_delta_global.json`.
    Copy that implementation verbatim from the card rather than reimplementing it here,
    then make this a thin wrapper that returns a DecoderBundle.

    Keeping model and prior in one object is deliberate: the card's best-practice note says to
    use the `mean_delta_global.json` belonging to the decoder you are using, and the easiest
    way to violate that is to load them separately.
    """
    raise NotImplementedError(
        "Copy load_decoder from the model card, then wrap it. See scripts/00_verify_reproduction.py."
    )


def build_decoder(input_dim: int, hidden_dims: list[int]):
    """Construct an untrained decoder with the same architecture as the shipped ones.

    TODO(verify): mirror the card's `ExpressionDecoder` class exactly. Arm C is only
    interpretable if the retrained decoder differs from the shipped one in its *weights*
    and nothing else. If you change the architecture you are measuring something else.
    """
    raise NotImplementedError("Mirror the card's ExpressionDecoder class.")


def train_decoder(
    features,
    targets,
    control_expression,
    *,
    hidden_dims: list[int],
    loss: str = "huber",
    epochs: int = 200,
    seed: int = 20261208,
):
    """Train one Arm-C decoder on a single fold.

    Runs in seconds to minutes on CPU, because Stage 1 outputs are cached before this point.
    Call it strictly inside a fold: `splits.check_no_donor_leak(fold)` first.

    Targets are observed deltas, observed minus the fold's own mean-shifted baseline.
    An auxiliary cosine-similarity term over the top-200 DEGs is in the preregistration;
    if you drop it, record that in LOG.md as a deviation.
    """
    raise NotImplementedError

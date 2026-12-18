"""Unit tests for load_local_decoder() and the afriperturb CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import safetensors.torch

from cellgemma_audit import cli, decoder


def test_load_local_decoder_roundtrip(tmp_path: Path):
    model = decoder.build_decoder(4 + decoder.N_TASKS, [32, 32, 32]).eval()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    safetensors.torch.save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps({"input_dim": 4 + decoder.N_TASKS, "hidden_dims": [32, 32, 32]}), encoding="utf-8"
    )
    (tmp_path / "mean_delta_global.json").write_text(json.dumps({"GENE1": 0.25, "GENE2": -0.1}), encoding="utf-8")

    bundle = decoder.load_local_decoder(tmp_path)
    assert bundle.input_dim == 12
    assert bundle.hidden_dims == [32, 32, 32]
    assert len(bundle.mean_deltas) == 2

    genes = ["GENE1", "GENE2"]
    ctrl = np.array([1.0, 1.0], dtype=np.float32)
    base = np.array([1.25, 0.9], dtype=np.float32)
    pred, _ = decoder.reconstruct("", genes, ctrl, base, bundle.model)
    np.testing.assert_array_equal(pred, base)


def test_cli_info_and_verify(tmp_path: Path, capsys):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "google/cellgemma-e4b" in out

    # Verify works on a synthetic local decoder directory
    model = decoder.build_decoder(4 + decoder.N_TASKS, [32, 32, 32]).eval()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    safetensors.torch.save_file(state, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        json.dumps({"input_dim": 4 + decoder.N_TASKS, "hidden_dims": [32, 32, 32]}), encoding="utf-8"
    )
    (tmp_path / "mean_delta_global.json").write_text(json.dumps({"G1": 0.1, "G2": -0.1}), encoding="utf-8")

    assert cli.main(["verify", "--dir", str(tmp_path)]) == 0
    vout = capsys.readouterr().out
    assert "prior_only_exact=True" in vout

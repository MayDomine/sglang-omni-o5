# SPDX-License-Identifier: Apache-2.0
"""Tests for the sampling defaults a MiniCPM-o checkpoint declares."""

from __future__ import annotations

import json
from pathlib import Path

from sglang_omni.models.minicpm_o import generation_defaults
from sglang_omni.models.minicpm_o.native_config import MiniCPMODuplexSampling

# The values a 5.0 checkpoint ships; see generation_config.json in the model directory.
CHECKPOINT_GENERATION_CONFIG = {
    "do_sample": True,
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
    "chat_template_kwargs": {"enable_thinking": False},
}


def write_model_dir(tmp_path: Path, generation_config: dict | None) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    if generation_config is not None:
        (model_dir / "generation_config.json").write_text(json.dumps(generation_config))
    return model_dir


def test_read_generation_config_returns_declared_values(tmp_path: Path) -> None:
    model_dir = write_model_dir(tmp_path, CHECKPOINT_GENERATION_CONFIG)
    assert generation_defaults.read_generation_config(model_dir) == (
        CHECKPOINT_GENERATION_CONFIG
    )


def test_read_generation_config_without_file_returns_empty(tmp_path: Path) -> None:
    model_dir = write_model_dir(tmp_path, None)
    assert generation_defaults.read_generation_config(model_dir) == {}


def test_sampling_overrides_maps_checkpoint_fields() -> None:
    overrides = generation_defaults.sampling_overrides(CHECKPOINT_GENERATION_CONFIG)
    assert overrides == {
        "greedy": False,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
    }


def test_sampling_overrides_omits_absent_fields() -> None:
    overrides = generation_defaults.sampling_overrides({"temperature": 0.6})
    assert overrides == {"temperature": 0.6}


def test_sampling_overrides_maps_disabled_sampling_to_greedy() -> None:
    overrides = generation_defaults.sampling_overrides({"do_sample": False})
    assert overrides == {"greedy": True}


def test_assumed_values_track_the_duplex_sampler_defaults() -> None:
    defaults = MiniCPMODuplexSampling().model_dump()
    for name, value in generation_defaults.ASSUMED_DUPLEX_SAMPLING.items():
        assert defaults[name] == value

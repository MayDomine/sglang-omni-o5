# SPDX-License-Identifier: Apache-2.0
"""Sampling defaults declared by a MiniCPM-o checkpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

GENERATION_CONFIG_FILE = "generation_config.json"

# Checkpoint fields that the duplex sampler schema uses under the same name.
SAMPLING_FIELDS = ("temperature", "top_k", "top_p")

# Assumed values. The MiniCPM-o 5.5 checkpoints declare none of these, so they keep
# the 4.5 sampler defaults from MiniCPMODuplexSampling. A unit test pins them to
# that schema, so a change there fails here instead of drifting silently.
ASSUMED_DUPLEX_SAMPLING = {
    "talker_temperature": 0.8,
    "talker_repetition_penalty": 1.05,
    "force_listen_count": 3,
    "listen_prob_scale": 1.0,
    "max_new_tokens_per_unit": 20,
}


def read_generation_config(model_path: str | Path) -> dict:
    """Return the checkpoint generation config, or an empty dict when it has none."""
    path = Path(model_path) / GENERATION_CONFIG_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def sampling_overrides(generation_config: Mapping[str, object]) -> dict:
    """Return the sampler values the checkpoint declares, named as the duplex schema."""
    overrides: dict[str, object] = {}
    if "do_sample" in generation_config:
        overrides["greedy"] = not bool(generation_config["do_sample"])
    for name in SAMPLING_FIELDS:
        value = generation_config.get(name)
        if value is not None:
            overrides[name] = value
    return overrides


def duplex_sampling_defaults(config: object) -> dict[str, object]:
    """The duplex sampler defaults a session inherits.

    The class defaults apply unless ``sampling_from_generation_config`` asks for
    the checkpoint's own ``generation_config.json`` values, which then replace
    them. Fields the deployment config sets explicitly win over both, and a
    session's ``session.update`` sampling still wins over this result. The flag is
    off by default so the served behaviour stays the one the CI calibrates.
    """
    from .native_config import MiniCPMODuplexSampling

    values: dict[str, object] = MiniCPMODuplexSampling().model_dump()
    if getattr(config, "sampling_from_generation_config", False):
        values.update(sampling_overrides(read_generation_config(config.model_path)))
    else:
        pass
    values.update(
        {
            name: getattr(config.sampling, name)
            for name in config.sampling.model_fields_set
        }
    )
    return values

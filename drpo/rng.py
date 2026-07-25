from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


STREAM_ORDER = (
    "actor_init", "base_init", "geo_init", "geo_mask", "geo_subset", "replay",
    "td3_target_noise", "env_exploration", "env_reset", "eval_env",
    "diagnostic_batch", "calibration_batch",
)


@dataclass
class RNGStreams:
    top_level_seed: int
    generators: dict[str, np.random.Generator]
    spawn_keys: dict[str, tuple[int, ...]]

    @classmethod
    def derive(cls, seed: int) -> "RNGStreams":
        children = np.random.SeedSequence(seed).spawn(len(STREAM_ORDER))
        return cls(seed, {name: np.random.default_rng(child) for name, child in zip(STREAM_ORDER, children, strict=True)}, {name: child.spawn_key for name, child in zip(STREAM_ORDER, children, strict=True)})

    def __getitem__(self, name: str) -> np.random.Generator:
        return self.generators[name]

    def state_dict(self) -> dict[str, Any]:
        return {name: gen.bit_generator.state for name, gen in self.generators.items()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if set(state) != set(STREAM_ORDER):
            raise ValueError("RNG state keys do not match fixed stream order")
        for name, value in state.items():
            self.generators[name].bit_generator.state = value

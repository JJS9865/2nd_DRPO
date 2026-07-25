from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def save_checkpoint(path: Path, *, base_state: dict[str, Any], geometry_state: dict[str, Any], replay_state: dict[str, Any], rng_state: dict[str, Any], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 1, "base": base_state, "geometry": geometry_state, "replay": replay_state, "rng": rng_state, "metadata": metadata}, path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    for key in ("base", "geometry", "replay", "rng", "metadata"):
        if key not in payload:
            raise ValueError(f"checkpoint missing {key}")
    return payload


def save_diagnostic_manifest(path: Path, transition_ids: np.ndarray, *, step: int, seed: int, kind: str) -> None:
    ids = np.asarray(transition_ids, dtype=np.int64)
    if ids.ndim != 1 or np.unique(ids).size != ids.size:
        raise ValueError("diagnostic transition IDs must be a unique vector")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format_version": 1, "step": step, "seed": seed, "kind": kind, "transition_ids": ids.tolist()}, indent=2) + "\n")


def load_diagnostic_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if payload.get("format_version") != 1:
        raise ValueError("unsupported diagnostic manifest format")
    return payload

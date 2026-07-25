from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable

from .config import FrozenConfig, load_frozen_config
from .errors import HaltCode, PilotHalt


class Stage(StrEnum):
    STAGE_0 = "stage0"
    STAGE_1 = "stage1"
    STAGE_2 = "stage2"
    STAGE_3A = "stage3a"
    STAGE_3B = "stage3b"
    STAGE_4A = "stage4a"
    STAGE_4B = "stage4b"
    STAGE_5A = "stage5a"
    STAGE_5 = "stage5"


@dataclass(frozen=True)
class StageRequest:
    stage: Stage
    seed: int
    branch: str
    output_dir: Path


class StageRunner:
    """Validated later-phase interface; Phase B intentionally executes none of these methods."""

    def __init__(self, root: Path) -> None:
        self.config: FrozenConfig = load_frozen_config(root)

    def validate_request(self, request: StageRequest, *, tier1_passed: bool, gpu_preflight_passed: bool = False) -> None:
        if not tier1_passed:
            raise PilotHalt(HaltCode.HALT_TIER1_FAILURE, "Tier 1 must pass before Stage 0")
        if request.branch not in {"shadow", "recursive"}:
            raise ValueError("branch must be shadow or recursive")
        if request.stage != Stage.STAGE_0 and not gpu_preflight_passed:
            raise PilotHalt(HaltCode.HALT_GPU_PREFLIGHT_REQUIRED, "GPU preflight required before GPU phases")

    def run(self, request: StageRequest, implementation: Callable[[StageRequest, FrozenConfig], None], *, tier1_passed: bool, gpu_preflight_passed: bool = False) -> None:
        self.validate_request(request, tier1_passed=tier1_passed, gpu_preflight_passed=gpu_preflight_passed)
        implementation(request, self.config)

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np

from .calibration import MatchedRateResult, matched_rate_threshold
from .errors import HaltCode, PilotHalt


class Arm(IntEnum):
    STANDARD_TD3 = 1
    TD3_WITH_SHADOW_GEOMETRY = 2
    ISOTROPIC_NO_GATE = 3
    ISOTROPIC_NORM_GATE = 4
    ANISOTROPIC_R_NO_GATE = 5
    CANONICAL_DRPO = 6
    ANISOTROPIC_EUCLIDEAN_MATCHED = 7
    ISOTROPIC_MATCHED_RATE = 8
    ANISOTROPIC_MATCHED_RATE = 9


@dataclass(frozen=True)
class StagePlan:
    name: str
    environment_id: str
    steps: int
    seeds: tuple[int, ...]
    arms: tuple[Arm, ...]
    branch: Literal["base", "shadow", "recursive", "selected"]


STAGE_PLANS = {
    "stage0": StagePlan("stage0", "Walker2d-v5", 100_000, (0, 1), (Arm.STANDARD_TD3,), "base"),
    "stage1": StagePlan("stage1", "Walker2d-v5", 500_000, (10, 11, 12), (Arm.TD3_WITH_SHADOW_GEOMETRY,), "shadow"),
    "stage4a": StagePlan("stage4a", "Walker2d-v5", 500_000, (20, 21, 22), tuple(Arm), "selected"),
    "stage4b": StagePlan("stage4b", "Walker2d-v5", 1_000_000, (30, 31, 32, 33, 34), tuple(Arm), "selected"),
    "stage5a": StagePlan("stage5a", "Ant-v5", 500_000, (40, 41, 42), tuple(), "selected"),
    "stage5": StagePlan("stage5", "Ant-v5", 1_000_000, (50, 51, 52, 53, 54), tuple(Arm(i) for i in range(1, 7)), "selected"),
}


@dataclass(frozen=True)
class DiagnosticSchedule:
    cheap_every_actor_update: bool = True
    periodic_steps: int = 5_000
    periodic_size: int = 1_024
    major_steps: int = 100_000
    major_size: int = 8_192

    def due(self, environment_step: int) -> tuple[bool, bool]:
        return environment_step > 0 and environment_step % self.periodic_steps == 0, environment_step > 0 and environment_step % self.major_steps == 0


def select_norm_gate(active_rates_by_seed: dict[int, dict[float, float]]) -> float:
    candidates = (0.5, 1.0, 2.0)
    medians = {c: float(np.median([active_rates_by_seed[s][c] for s in sorted(active_rates_by_seed)])) for c in candidates}
    selected = 1.0 if 0.2 <= medians[1.0] <= 0.8 else min(candidates, key=lambda c: (abs(medians[c] - 0.5), -c))
    if sum(0.2 <= active_rates_by_seed[s][selected] <= 0.8 for s in active_rates_by_seed) < 2:
        raise PilotHalt(HaltCode.HALT_STAGE3A_GATE_FAILURE, "norm-scale gate fails 2-of-3 seed acceptance")
    return selected


def select_matched_rate(scores_by_seed: dict[int, np.ndarray]) -> MatchedRateResult:
    result = matched_rate_threshold(scores_by_seed, target_rate=0.5, min_per_seed=2048)
    if abs(result.achieved_rate - 0.5) > 0.02:
        raise PilotHalt(HaltCode.HALT_MATCHED_RATE_FIT_FAILURE, "matched-rate achieved rate outside 0.02 tolerance")
    return result


def select_eta(rejection_by_eta_seed_arm: dict[float, dict[int, dict[int, float | None]]]) -> tuple[float, ...]:
    survivors = []
    for eta in (0.01, 0.025, 0.05):
        seed_passes = 0
        for arm_rates in rejection_by_eta_seed_arm[eta].values():
            values = [arm_rates.get(arm) for arm in (3, 5, 6)]
            if all(value is not None for value in values) and max(float(value) for value in values) <= 0.10:
                seed_passes += 1
        if seed_passes >= 2:
            survivors.append(eta)
    return tuple(survivors)


def select_stage3b_candidate(passing: dict[tuple[float, float], int], vetoed: set[tuple[float, float]]) -> tuple[float, float]:
    order = ((0.025, 3e-4), (0.025, 1e-4), (0.01, 3e-4), (0.01, 1e-4))
    for candidate in order:
        if passing.get(candidate, 0) >= 2 and candidate not in vetoed:
            return candidate
    raise PilotHalt(HaltCode.HALT_STAGE3B_REALIZATION_FAILURE, "no Stage-3B candidate passes seed majority and hard veto")


def stage4_go(direction_seed_pass: list[bool], realization_seed_pass: list[bool], gate_seed_pass: list[bool], *, confirmatory: bool) -> bool:
    required = 4 if confirmatory else 2
    expected = 5 if confirmatory else 3
    if not all(len(values) == expected for values in (direction_seed_pass, realization_seed_pass, gate_seed_pass)):
        raise ValueError("incorrect Stage-4 seed count")
    return all(sum(values) >= required for values in (direction_seed_pass, realization_seed_pass, gate_seed_pass))


def substrate_decision(flagged_shadow_seeds: list[bool], flagged_recursive_seeds: list[bool] | None = None) -> Literal["shadow", "recursive"]:
    if len(flagged_shadow_seeds) != 3:
        raise ValueError("substrate decision requires three development seeds")
    if sum(flagged_shadow_seeds) < 2:
        return "shadow"
    if flagged_recursive_seeds is None:
        return "recursive"
    if len(flagged_recursive_seeds) != 3:
        raise ValueError("recursive substrate decision requires three development seeds")
    if sum(flagged_recursive_seeds) >= 2:
        raise PilotHalt(HaltCode.HALT_SUBSTRATE_NONSTATIONARY, "both production geometry substrates failed")
    return "recursive"

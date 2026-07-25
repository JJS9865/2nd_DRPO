from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvaluationEpisode:
    trigger_step: int
    episode_index: int
    reset_seed: int | None
    episode_return: float
    episode_length: int
    terminated: bool
    truncated: bool


@dataclass
class Stage0Counters:
    environment_steps: int = 0
    replay_insertions: int = 0
    replay_samples: int = 0
    critic_optimizer_steps: int = 0
    actor_optimizer_steps: int = 0
    critic_target_updates: int = 0
    actor_target_updates: int = 0
    evaluation_triggers: int = 0
    evaluation_episodes: int = 0
    completed_training_episodes: int = 0
    truncated_training_episodes: int = 0


@dataclass
class NumericalHealth:
    all_finite: bool = True
    checked_quantities: dict[str, int] = field(default_factory=dict)
    action_lower_violation_max: float = 0.0
    action_upper_violation_max: float = 0.0
    action_bound_violation_count: int = 0


@dataclass
class Stage0SeedReport:
    seed: int
    status: str
    device: str
    expected: dict[str, int]
    observed: dict[str, int]
    counters: Stage0Counters
    numerical_health: NumericalHealth
    evaluation_steps: list[int]
    evaluation_episode_counts: dict[str, int]
    evaluations: list[EvaluationEpisode]
    checkpoint_path: str
    test_state_manifest_path: str
    replay_transition_id_manifest_path: str
    checkpoint_roundtrip_max_action_error: float
    checkpoint_roundtrip_exact_equal: bool
    top_level_seed: int
    child_rng_initial_states: dict[str, Any]
    child_rng_final_states: dict[str, Any]
    geometry_rng_streams_unchanged: bool
    reset_behavior: str
    evaluation_seed_behavior: str
    replay_transition_id_first: int | None
    replay_transition_id_last: int | None
    elapsed_seconds: float
    failure_reason: str | None = None


@dataclass
class Stage0AggregateReport:
    format_version: int
    stage: str
    status: str
    implementation_commit: str
    source_pin: str
    manifest_sha256: str
    specification_hashes: dict[str, str]
    exact_command: str
    device: str
    production_configuration: dict[str, Any]
    seed_reports: list[Stage0SeedReport]
    elapsed_seconds: float
    stage0_results_reusable_as_later_training_data: bool = False


def write_report(path: Path, report: Stage0AggregateReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2) + "\n")


def read_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())

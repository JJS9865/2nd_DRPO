from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatchedRateResult:
    threshold: float
    achieved_rate: float
    target_rate: float
    candidate_count: int


def matched_rate_threshold(scores_by_seed: dict[int, np.ndarray], target_rate: float = 0.5, min_per_seed: int = 2048) -> MatchedRateResult:
    cleaned: dict[int, np.ndarray] = {}
    for seed in sorted(scores_by_seed):
        values = np.asarray(scores_by_seed[seed], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size < min_per_seed:
            raise ValueError(f"seed {seed} has {values.size} finite scores < {min_per_seed}")
        cleaned[seed] = values
    candidates = np.unique(np.concatenate(list(cleaned.values())))
    if candidates.size == 0:
        raise ValueError("no finite threshold candidates")
    def rate(threshold: float) -> float:
        return float(np.mean([np.mean(values > threshold) for values in cleaned.values()]))
    rates = np.asarray([rate(float(candidate)) for candidate in candidates])
    distances = np.abs(rates - target_rate)
    best_distance = distances.min()
    tied = np.flatnonzero(distances == best_distance)
    best = int(tied[-1])  # candidates sorted ascending: larger threshold tie-break
    return MatchedRateResult(float(candidates[best]), float(rates[best]), target_rate, int(candidates.size))


def conformal_order_statistic(scores: np.ndarray, alpha: float) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or not 0 < alpha < 1:
        raise ValueError("invalid conformal scores or alpha")
    k = min(values.size, int(np.ceil((values.size + 1) * (1.0 - alpha))))
    return float(np.partition(values, k - 1)[k - 1])

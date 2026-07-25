from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .geometry import GeometryState


@dataclass(frozen=True)
class OperatorResult:
    kind: str
    delta: torch.Tensor
    active: bool
    t_value: float | None
    x: torch.Tensor | None
    kappa_r: float | None
    cosine_iso_aniso: float | None


def isotropic(mu: torch.Tensor, eta: float, rho: float, *, valid: bool = True, epsilon: float = 1e-8) -> OperatorResult:
    if mu.dtype != torch.float64 or mu.ndim != 1:
        raise ValueError("mu must be float64 vector")
    norm = torch.linalg.vector_norm(mu)
    active = bool(valid and norm > rho and norm > epsilon)
    delta = eta * mu / norm if active else torch.zeros_like(mu)
    return OperatorResult("isotropic", delta, active, float(norm.square()), None, None, None)


def anisotropic(state: GeometryState, eta: float, rho: float, *, kind: Literal["canonical", "euclidean"] = "canonical", epsilon_t: float = 1e-8, epsilon_cos: float = 1e-8) -> OperatorResult:
    if not state.valid or state.mu is None or state.cholesky is None:
        size = 0 if state.mu is None else state.mu.numel()
        return OperatorResult(kind, torch.zeros(size, dtype=torch.float64), False, None, None, None, None)
    mu = state.mu
    x = torch.cholesky_solve(mu[:, None], state.cholesky).squeeze(1)
    t = torch.dot(mu, x)
    stored_sqrt_t = torch.sqrt(torch.clamp_min(t, 0.0))
    if kind == "canonical":
        active = bool(stored_sqrt_t > rho and t > epsilon_t)
        delta = eta * x / stored_sqrt_t if active else torch.zeros_like(mu)
    else:
        x_norm = torch.linalg.vector_norm(x)
        active = bool(x_norm > epsilon_t)
        delta = eta * x / x_norm if active else torch.zeros_like(mu)
    kappa = float(torch.dot(x, x) / t) if t > epsilon_t else None
    mu_norm, x_norm = torch.linalg.vector_norm(mu), torch.linalg.vector_norm(x)
    cosine = float(torch.dot(mu, x) / (mu_norm * x_norm)) if mu_norm > epsilon_cos and x_norm > epsilon_cos else None
    return OperatorResult(kind, delta, active, float(t), x, kappa, cosine)


@dataclass(frozen=True)
class ExecutionResult:
    delta_op: torch.Tensor
    delta_exec: torch.Tensor
    action_target: torch.Tensor
    active: torch.Tensor
    execution: torch.Tensor
    feasible: torch.Tensor


def execution_filter(old_action: torch.Tensor, delta_op: torch.Tensor, active: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> ExecutionResult:
    if old_action.shape != delta_op.shape or active.shape != old_action.shape[:-1]:
        raise ValueError("execution-filter shape mismatch")
    raw_target = old_action + delta_op
    feasible = ((raw_target >= low) & (raw_target <= high)).all(dim=-1)
    execution = active & feasible
    delta_exec = torch.where(execution.unsqueeze(-1), delta_op, torch.zeros_like(delta_op))
    return ExecutionResult(delta_op, delta_exec, old_action + delta_exec, active, execution, feasible)


def rate_summary(valid: torch.Tensor, active: torch.Tensor, execution: torch.Tensor) -> dict[str, float | None]:
    if valid.ndim != 1 or active.shape != valid.shape or execution.shape != valid.shape:
        raise ValueError("rate masks must be aligned vectors")
    n = valid.numel()
    active_count = int(active.sum())
    return {"q_valid": float(valid.sum()) / n, "q_active": active_count / n, "q_exec": float(execution.sum()) / n, "q_reject": None if active_count == 0 else float((active & ~execution).sum()) / active_count}


def max_rejection(rates_by_arm: dict[int, float | None]) -> float | None:
    required = (3, 5, 6)
    if any(rates_by_arm.get(k) is None for k in required):
        return None
    return max(float(rates_by_arm[k]) for k in required)

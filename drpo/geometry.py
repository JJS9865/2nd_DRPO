from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class GeometryState:
    mu: torch.Tensor | None
    covariance: torch.Tensor | None
    covariance_floored_pre_resym: torch.Tensor | None
    risk: torch.Tensor | None
    cholesky: torch.Tensor | None
    n_valid: int
    scale: float | None
    raw_valid: bool
    valid: bool
    condition_number: float | None
    failure: str | None


def construct_geometry(gradients: torch.Tensor, epsilon_scale: float, shrinkage: float, *, n_min: int = 8, epsilon_floor: float = 1e-2, kappa_max: float = 1e3) -> GeometryState:
    if gradients.ndim != 2 or gradients.dtype != torch.float64:
        raise ValueError("per-state gradients must be float64 [N_G,d_a]")
    if not (0 <= shrinkage <= 1) or epsilon_scale < 0:
        raise ValueError("invalid geometry controls")
    finite = torch.isfinite(gradients).all(dim=1)
    valid_gradients = gradients[finite]
    n_valid, action_dim = valid_gradients.shape[0], gradients.shape[1]
    if n_valid == 0:
        return GeometryState(None, None, None, None, None, 0, None, False, False, None, "no_finite_gradients")
    mu = valid_gradients.mean(dim=0)
    if n_valid < 2:
        return GeometryState(mu, None, None, None, None, n_valid, None, False, False, None, "n_valid_below_2")
    centered = valid_gradients - mu
    covariance = centered.T @ centered / (n_valid - 1)
    scale_tensor = torch.trace(covariance) / action_dim
    scale = float(scale_tensor)
    raw_valid = n_valid >= n_min and scale > epsilon_scale
    if not raw_valid:
        reason = "n_valid_below_n_min" if n_valid < n_min else "raw_scale_collapse"
        return GeometryState(mu, covariance, None, None, None, n_valid, scale, False, False, None, reason)
    symmetric = 0.5 * (covariance + covariance.T)
    shrunk = (1.0 - shrinkage) * symmetric + shrinkage * scale_tensor * torch.eye(action_dim, dtype=torch.float64, device=gradients.device)
    eigenvalues, eigenvectors = torch.linalg.eigh(shrunk)
    mean_eigenvalue = eigenvalues.mean()
    floored_values = torch.maximum(eigenvalues, epsilon_floor * mean_eigenvalue)
    floored_pre = (eigenvectors * floored_values.unsqueeze(0)) @ eigenvectors.T
    floored = 0.5 * (floored_pre + floored_pre.T)
    trace_scale = torch.trace(floored) / action_dim
    risk = floored / trace_scale
    try:
        risk_eigenvalues = torch.linalg.eigvalsh(risk)
        condition = float(risk_eigenvalues[-1] / risk_eigenvalues[0])
        cholesky = torch.linalg.cholesky(risk)
    except RuntimeError as exc:
        return GeometryState(mu, covariance, floored_pre, risk, None, n_valid, scale, True, False, None, f"cholesky_failure:{exc}")
    valid = bool(torch.isfinite(risk).all() and torch.isfinite(cholesky).all() and risk_eigenvalues[0] > 0 and condition <= kappa_max and abs(float(torch.trace(risk) / action_dim) - 1.0) <= 1e-10)
    return GeometryState(mu, covariance, floored_pre, risk, cholesky if valid else None, n_valid, scale, True, valid, condition, None if valid else "validation_failure")


def construct_geometry_batch(gradients: torch.Tensor, epsilon_scale: float, shrinkage: float, **kwargs: float | int) -> list[GeometryState]:
    if gradients.ndim != 3 or gradients.dtype != torch.float64:
        raise ValueError("gradients must be float64 [N_G,B,d_a]")
    return [construct_geometry(gradients[:, b, :], epsilon_scale, shrinkage, **kwargs) for b in range(gradients.shape[1])]


def d_relative(state: GeometryState, epsilon_d: float = 1e-8) -> float | None:
    if state.mu is None or state.covariance is None:
        return None
    return float(torch.trace(state.covariance) / (state.mu.square().sum() + epsilon_d))


def fit_epsilon_scale(scales_by_seed: dict[int, np.ndarray], n_valid_by_seed: dict[int, np.ndarray], *, n_min: int = 8, min_total: int = 8192, min_per_seed: int = 2048) -> float:
    eligible: list[np.ndarray] = []
    for seed in sorted(scales_by_seed):
        scales = np.asarray(scales_by_seed[seed], dtype=np.float64)
        n_valid = np.asarray(n_valid_by_seed[seed], dtype=np.int64)
        selected = scales[(n_valid >= n_min) & np.isfinite(scales)]
        if selected.size < min_per_seed:
            raise ValueError(f"epsilon-scale seed {seed} has {selected.size} < {min_per_seed} eligible states")
        eligible.append(selected)
    pooled = np.concatenate(eligible) if eligible else np.empty(0)
    if pooled.size < min_total:
        raise ValueError(f"epsilon-scale total {pooled.size} < {min_total}")
    return max(1e-12, 1e-6 * float(np.median(pooled)))

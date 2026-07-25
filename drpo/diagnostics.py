from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def actor_realization_loss(actor: nn.Module, states: torch.Tensor, action_target: torch.Tensor) -> torch.Tensor:
    prediction = actor(states)
    if prediction.shape != action_target.shape:
        raise ValueError("actor target shape mismatch")
    return (prediction - action_target.detach()).square().sum(dim=-1).mean()


@dataclass(frozen=True)
class RealizationDiagnostics:
    cosine: torch.Tensor
    norm_ratio: torch.Tensor
    residual_norm: torch.Tensor
    margin: torch.Tensor
    q_uncertified: float
    q_postbound: float


def realized_diagnostics(old_action: torch.Tensor, new_action: torch.Tensor, delta_exec: torch.Tensor, execution: torch.Tensor, valid: torch.Tensor, mu: torch.Tensor, rho: torch.Tensor, eta: float, *, arm: int, risk: torch.Tensor | None = None) -> RealizationDiagnostics:
    d_real = new_action - old_action
    selected_d, selected_delta = d_real[execution], delta_exec[execution]
    if selected_d.numel() == 0:
        empty = torch.empty(0, dtype=d_real.dtype, device=d_real.device)
        cosine = norm_ratio = residual = margin = empty
    else:
        d_norm = torch.linalg.vector_norm(selected_d, dim=-1)
        delta_norm = torch.linalg.vector_norm(selected_delta, dim=-1)
        cosine = torch.sum(selected_d * selected_delta, dim=-1) / (d_norm * delta_norm)
        norm_ratio = d_norm / delta_norm
        residual = torch.linalg.vector_norm(selected_d - selected_delta, dim=-1)
        if arm in (3, 4, 7, 8):
            metric_norm = d_norm
        else:
            if risk is None:
                raise ValueError("anisotropic realized margin requires risk matrices")
            risk_selected = risk[execution]
            metric_norm = torch.sqrt(torch.einsum("bi,bij,bj->b", selected_d, risk_selected, selected_d))
        margin = torch.sum(mu[execution] * selected_d, dim=-1) - rho[execution] * metric_norm
    epsilon_post = 1e-6 * max(1.0, eta)
    q_uncertified = float(((~valid) & (torch.linalg.vector_norm(d_real, dim=-1) > epsilon_post)).double().mean())
    operational = torch.linalg.vector_norm(d_real, dim=-1)
    if arm in (5, 6, 9):
        if risk is None:
            raise ValueError("anisotropic postbound requires risk matrices")
        r_norm = torch.sqrt(torch.clamp_min(torch.einsum("bi,bij,bj->b", d_real, risk, d_real), 0.0))
        operational = torch.where(valid, r_norm, operational)
    q_postbound = float((operational > eta + epsilon_post).double().mean())
    return RealizationDiagnostics(cosine, norm_ratio, residual, margin, q_uncertified, q_postbound)


def margin_isotropic(mu: torch.Tensor, displacement: torch.Tensor, rho: float) -> torch.Tensor:
    return torch.dot(mu, displacement) - rho * torch.linalg.vector_norm(displacement)


def margin_anisotropic(mu: torch.Tensor, displacement: torch.Tensor, rho: float, risk: torch.Tensor) -> torch.Tensor:
    return torch.dot(mu, displacement) - rho * torch.sqrt(torch.dot(displacement, risk @ displacement))

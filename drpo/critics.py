from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SingleQCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.l1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, hidden_dim)
        self.l3 = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        if state.ndim != 2 or action.ndim != 2 or state.shape[0] != action.shape[0]:
            raise ValueError("critic expects aligned rank-2 state/action tensors")
        q = F.relu(self.l1(torch.cat((state, action), dim=1)))
        q = F.relu(self.l2(q))
        return self.l3(q)


class GeometryEnsemble(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, n_geo: int = 10, hidden_dim: int = 256) -> None:
        super().__init__()
        self.critics = nn.ModuleList([SingleQCritic(state_dim, action_dim, hidden_dim) for _ in range(n_geo)])

    @property
    def n_geo(self) -> int:
        return len(self.critics)

    def action_gradients(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        gradients = []
        for critic in self.critics:
            action_i = action.detach().clone().requires_grad_(True)
            q_i = critic(state, action_i)
            gradients.append(torch.autograd.grad(q_i.sum(), action_i, create_graph=False, retain_graph=False)[0])
        result = torch.stack(gradients, dim=0)
        if result.shape != (self.n_geo, state.shape[0], action.shape[1]):
            raise AssertionError("geometry gradient shape violation")
        return result


@dataclass(frozen=True)
class GeometryStepResult:
    losses: tuple[float | None, ...]
    stepped: tuple[bool, ...]
    recursive_subset: tuple[int, int] | None
    targets_updated: bool


class GeometryTrainer:
    def __init__(self, ensemble: GeometryEnsemble, branch: Literal["shadow", "recursive"], critic_lr: float = 3e-4, tau: float = 0.005, policy_freq: int = 2) -> None:
        self.ensemble, self.branch, self.tau, self.policy_freq, self.total_it = ensemble, branch, tau, policy_freq, 0
        self.optimizers = [torch.optim.Adam(critic.parameters(), lr=critic_lr) for critic in ensemble.critics]
        self.targets = copy.deepcopy(ensemble) if branch == "recursive" else None
        if self.targets is not None:
            for parameter in self.targets.parameters():
                parameter.requires_grad_(False)

    def recursive_target(self, next_state: torch.Tensor, next_action: torch.Tensor, reward: torch.Tensor, not_done: torch.Tensor, discount: float, rng_subset: np.random.Generator) -> tuple[torch.Tensor, tuple[int, int]]:
        if self.targets is None:
            raise RuntimeError("recursive target requested for shadow branch")
        subset = tuple(sorted(map(int, rng_subset.choice(self.ensemble.n_geo, size=2, replace=False))))
        with torch.no_grad():
            q0 = self.targets.critics[subset[0]](next_state, next_action)
            q1 = self.targets.critics[subset[1]](next_state, next_action)
            target = reward + not_done * discount * torch.minimum(q0, q1)
        return target, subset

    def step(self, state: torch.Tensor, action: torch.Tensor, masks: torch.Tensor, target: torch.Tensor, *, recursive_subset: tuple[int, int] | None = None) -> GeometryStepResult:
        if masks.dtype != torch.uint16 or masks.ndim != 1 or masks.shape[0] != state.shape[0]:
            raise ValueError("masks must be uint16[B]")
        self.total_it += 1
        losses: list[float | None] = []
        stepped: list[bool] = []
        for j, (critic, optimizer) in enumerate(zip(self.ensemble.critics, self.optimizers, strict=True)):
            include = ((masks.to(torch.int32) >> j) & 1).to(state.dtype).unsqueeze(1)
            count = include.sum()
            if int(count.item()) == 0:
                losses.append(None); stepped.append(False); continue
            prediction = critic(state, action)
            loss = (include * (prediction - target.detach()).square()).sum() / count
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach())); stepped.append(True)
        update_event = self.branch == "recursive" and self.total_it % self.policy_freq == 0
        if update_event:
            assert self.targets is not None
            with torch.no_grad():
                for online, frozen in zip(self.ensemble.parameters(), self.targets.parameters(), strict=True):
                    frozen.mul_(1.0 - self.tau).add_(online, alpha=self.tau)
        return GeometryStepResult(tuple(losses), tuple(stepped), recursive_subset, update_event)

    def state_dict(self) -> dict[str, Any]:
        return {"branch": self.branch, "tau": self.tau, "policy_freq": self.policy_freq, "total_it": self.total_it, "ensemble": self.ensemble.state_dict(), "targets": None if self.targets is None else self.targets.state_dict(), "optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["branch"] != self.branch:
            raise ValueError("geometry checkpoint branch mismatch")
        self.total_it = int(state["total_it"]); self.ensemble.load_state_dict(state["ensemble"])
        if self.targets is not None:
            self.targets.load_state_dict(state["targets"])
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)

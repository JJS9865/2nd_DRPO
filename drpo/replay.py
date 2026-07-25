from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ReplayBatch:
    transition_ids: np.ndarray
    state: torch.Tensor
    action: torch.Tensor
    next_state: torch.Tensor
    reward: torch.Tensor
    not_done: torch.Tensor
    geo_mask: torch.Tensor


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int = 1_000_000) -> None:
        if state_dim <= 0 or action_dim <= 0 or capacity <= 0:
            raise ValueError("replay dimensions and capacity must be positive")
        self.capacity, self.ptr, self.size, self.next_id = capacity, 0, 0, 0
        self.transition_ids = np.full(capacity, -1, dtype=np.int64)
        self.state = np.empty((capacity, state_dim), dtype=np.float32)
        self.action = np.empty((capacity, action_dim), dtype=np.float32)
        self.next_state = np.empty((capacity, state_dim), dtype=np.float32)
        self.reward = np.empty((capacity, 1), dtype=np.float32)
        self.not_done = np.empty((capacity, 1), dtype=np.float32)
        self.geo_mask = np.empty(capacity, dtype=np.uint16)

    def add(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray, reward: float, done: bool, rng_geo_mask: np.random.Generator, p_mask: float = 0.8, n_geo: int = 10) -> int:
        if not (0 <= p_mask <= 1) or not (1 <= n_geo <= 16):
            raise ValueError("invalid mask parameters")
        bits = rng_geo_mask.random(n_geo) < p_mask
        mask = np.uint16(sum((int(bit) << j) for j, bit in enumerate(bits)))
        idx, transition_id = self.ptr, self.next_id
        self.transition_ids[idx] = transition_id
        self.state[idx], self.action[idx], self.next_state[idx] = state, action, next_state
        self.reward[idx, 0], self.not_done[idx, 0], self.geo_mask[idx] = reward, 1.0 - float(done), mask
        self.ptr, self.size, self.next_id = (idx + 1) % self.capacity, min(self.size + 1, self.capacity), transition_id + 1
        return transition_id

    def sample_indices(self, batch_size: int, rng: np.random.Generator, replace: bool = True) -> np.ndarray:
        if self.size == 0 or batch_size <= 0 or (not replace and batch_size > self.size):
            raise ValueError("invalid replay sample request")
        return rng.choice(self.size, size=batch_size, replace=replace)

    def batch(self, indices: np.ndarray, device: torch.device | str = "cpu") -> ReplayBatch:
        idx = np.asarray(indices, dtype=np.int64)
        return ReplayBatch(self.transition_ids[idx].copy(), torch.as_tensor(self.state[idx], device=device), torch.as_tensor(self.action[idx], device=device), torch.as_tensor(self.next_state[idx], device=device), torch.as_tensor(self.reward[idx], device=device), torch.as_tensor(self.not_done[idx], device=device), torch.as_tensor(self.geo_mask[idx], device=device, dtype=torch.uint16))

    def state_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "ptr": self.ptr, "size": self.size, "next_id": self.next_id, "transition_ids": self.transition_ids.copy(), "state": self.state.copy(), "action": self.action.copy(), "next_state": self.next_state.copy(), "reward": self.reward.copy(), "not_done": self.not_done.copy(), "geo_mask": self.geo_mask.copy()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ("capacity", "ptr", "size", "next_id"):
            setattr(self, name, int(state[name]))
        for name in ("transition_ids", "state", "action", "next_state", "reward", "not_done", "geo_mask"):
            setattr(self, name, np.asarray(state[name]).copy())

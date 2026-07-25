from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch


def load_pinned_td3_module(root: Path) -> Any:
    reference = str((root / "original_td3").resolve())
    if reference not in sys.path:
        sys.path.insert(0, reference)
    import TD3  # type: ignore[import-not-found]
    return TD3


class BaseTD3Adapter:
    """Composition adapter preserving the pinned TD3 object without modifying its source."""

    def __init__(self, root: Path, state_dim: int, action_dim: int, max_action: float, **kwargs: Any) -> None:
        module = load_pinned_td3_module(root)
        self.policy = module.TD3(state_dim, action_dim, max_action, **kwargs)

    @property
    def actor(self) -> torch.nn.Module:
        return self.policy.actor

    @property
    def critic(self) -> torch.nn.Module:
        return self.policy.critic

    def state_dict(self) -> dict[str, Any]:
        return {"actor": self.policy.actor.state_dict(), "actor_target": self.policy.actor_target.state_dict(), "critic": self.policy.critic.state_dict(), "critic_target": self.policy.critic_target.state_dict(), "actor_optimizer": self.policy.actor_optimizer.state_dict(), "critic_optimizer": self.policy.critic_optimizer.state_dict(), "total_it": self.policy.total_it}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in ("actor", "actor_target", "critic", "critic_target"):
            getattr(self.policy, name).load_state_dict(state[name])
        self.policy.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.policy.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.policy.total_it = int(state["total_it"])

    def frozen_copy(self) -> "BaseTD3Adapter":
        return copy.deepcopy(self)

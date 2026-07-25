from __future__ import annotations

import copy
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F

from .base import BaseTD3Adapter
from .config import APPROVED_MANIFEST_SHA256, FrozenConfig, load_frozen_config, sha256_file
from .errors import Stage0Failure
from .replay import ReplayBuffer
from .rng import RNGStreams
from .serialization import load_checkpoint, save_checkpoint
from .stage0_report import EvaluationEpisode, NumericalHealth, Stage0Counters, Stage0SeedReport


@dataclass(frozen=True)
class Stage0RunConfig:
    environment_id: str = "Walker2d-v5"
    environment_steps: int = 100_000
    start_timesteps: int = 25_000
    batch_size: int = 256
    discount: float = 0.99
    tau: float = 0.005
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_frequency: int = 2
    exploration_noise: float = 0.1
    evaluation_frequency: int = 5_000
    evaluation_episodes: int = 10
    replay_capacity: int = 1_000_000

    def validate(self, *, test_mode: bool) -> None:
        production = Stage0RunConfig()
        if not test_mode and self != production:
            raise ValueError("production Stage 0 configuration is frozen; overrides require test_mode=True")
        for name in ("environment_steps", "start_timesteps", "batch_size", "policy_frequency", "evaluation_frequency", "evaluation_episodes", "replay_capacity"):
            if getattr(self, name) <= 0 and not (name == "start_timesteps" and getattr(self, name) == 0):
                raise ValueError(f"{name} must be positive")

    def expected_counts(self) -> dict[str, int]:
        critic_updates = max(0, self.environment_steps - self.start_timesteps)
        actor_updates = critic_updates // self.policy_frequency
        periodic = self.environment_steps // self.evaluation_frequency
        triggers = periodic + 1  # pinned pre-training evaluation at step zero
        return {"environment_steps": self.environment_steps, "replay_insertions": self.environment_steps, "replay_size": min(self.environment_steps, self.replay_capacity), "replay_samples": critic_updates, "critic_optimizer_steps": critic_updates, "actor_optimizer_steps": actor_updates, "critic_target_updates": actor_updates, "actor_target_updates": actor_updates, "evaluation_triggers": triggers, "evaluation_episodes": triggers * self.evaluation_episodes}


@dataclass
class Stage0TestHooks:
    critic_loss_transform: Callable[[torch.Tensor, int], torch.Tensor] | None = None
    action_transform: Callable[[np.ndarray, int], np.ndarray] | None = None


class Stage0Runner:
    """Instrumented base-only TD3 runner mirroring the pinned update/evaluation control flow."""

    def __init__(self, root: Path, seed: int, output_dir: Path, run_config: Stage0RunConfig | None = None, *, test_mode: bool = False, hooks: Stage0TestHooks | None = None) -> None:
        self.root = root.resolve()
        self.frozen: FrozenConfig = load_frozen_config(self.root)
        self.seed, self.output_dir, self.test_mode = int(seed), output_dir.resolve(), test_mode
        self.run_config = run_config or Stage0RunConfig()
        self.run_config.validate(test_mode=test_mode)
        if self.run_config.environment_id != self.frozen.walker2d_id and not test_mode:
            raise ValueError("production Stage 0 must use manifest Walker2d ID")
        self.hooks = hooks or Stage0TestHooks()
        self.device = torch.device("cpu")
        self.streams = RNGStreams.derive(self.seed)
        self.initial_rng_states = copy.deepcopy(self.streams.state_dict())
        self._stage0_mask_rng = np.random.default_rng(0)  # not a named stream; masks are disabled
        self.counters, self.health = Stage0Counters(), NumericalHealth()
        self.evaluations: list[EvaluationEpisode] = []
        self.evaluation_steps: list[int] = []
        self._closed = False
        # Preserve pinned source initialization/seeding behavior on CPU.
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.env = gym.make(self.run_config.environment_id)
        self.env.action_space.seed(self.seed)
        state_dim, action_dim = self.env.observation_space.shape[0], self.env.action_space.shape[0]
        max_action = float(self.env.action_space.high[0])
        self.base = BaseTD3Adapter(self.root, state_dim, action_dim, max_action, discount=self.run_config.discount, tau=self.run_config.tau, policy_noise=self.run_config.policy_noise * max_action, noise_clip=self.run_config.noise_clip * max_action, policy_freq=self.run_config.policy_frequency)
        if next(self.base.actor.parameters()).device.type != "cpu":
            raise RuntimeError("Stage 0 runner requires CPU base model")
        self.replay = ReplayBuffer(state_dim, action_dim, self.run_config.replay_capacity)
        self.max_action, self.action_dim = max_action, action_dim
        self.current_state: np.ndarray | None = None
        self.episode_reward, self.episode_steps = 0.0, 0

    @property
    def geometry_components_present(self) -> bool:
        return any(hasattr(self, name) for name in ("geometry_ensemble", "geometry_trainer", "drpo_operator", "actor_realization"))

    def _finite(self, quantity: str, value: Any, step: int) -> None:
        array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        self.health.checked_quantities[quantity] = self.health.checked_quantities.get(quantity, 0) + 1
        if not np.isfinite(array).all():
            self.health.all_finite = False
            raise Stage0Failure(step, quantity, "non-finite value detected")

    def _bounded_action(self, action: np.ndarray, step: int, quantity: str, low: np.ndarray | None = None, high: np.ndarray | None = None) -> None:
        low = self.env.action_space.low if low is None else low
        high = self.env.action_space.high if high is None else high
        lower = float(np.maximum(low - action, 0.0).max(initial=0.0)); upper = float(np.maximum(action - high, 0.0).max(initial=0.0))
        self.health.action_lower_violation_max = max(self.health.action_lower_violation_max, lower)
        self.health.action_upper_violation_max = max(self.health.action_upper_violation_max, upper)
        self._finite(quantity, action, step)
        if lower > 0 or upper > 0:
            self.health.action_bound_violation_count += 1
            raise Stage0Failure(step, quantity, f"action bounds violated: lower={lower}, upper={upper}")

    def _check_parameters(self, step: int) -> None:
        for name in ("actor", "critic", "actor_target", "critic_target"):
            module = getattr(self.base.policy, name)
            for parameter in module.parameters():
                self._finite(f"{name}_parameters", parameter, step)

    def _train_once(self, step: int) -> None:
        policy = self.base.policy
        policy.total_it += 1
        indices = self.replay.sample_indices(self.run_config.batch_size, self.streams["replay"], replace=True)
        batch = self.replay.batch(indices, self.device)
        self.counters.replay_samples += 1
        self._bounded_action(batch.action.cpu().numpy(), step, "replay_actions")
        with torch.no_grad():
            noise_np = self.streams["td3_target_noise"].normal(0.0, policy.policy_noise, size=tuple(batch.action.shape))
            noise = torch.as_tensor(noise_np, dtype=batch.action.dtype).clamp(-policy.noise_clip, policy.noise_clip)
            next_action = (policy.actor_target(batch.next_state) + noise).clamp(-policy.max_action, policy.max_action)
            target_q1, target_q2 = policy.critic_target(batch.next_state, next_action)
            bellman_target = batch.reward + batch.not_done * policy.discount * torch.minimum(target_q1, target_q2)
        self._finite("bellman_targets", bellman_target, step)
        current_q1, current_q2 = policy.critic(batch.state, batch.action)
        critic_loss = F.mse_loss(current_q1, bellman_target) + F.mse_loss(current_q2, bellman_target)
        if self.hooks.critic_loss_transform is not None:
            critic_loss = self.hooks.critic_loss_transform(critic_loss, step)
        self._finite("critic_loss", critic_loss, step)
        policy.critic_optimizer.zero_grad(); critic_loss.backward(); policy.critic_optimizer.step()
        self.counters.critic_optimizer_steps += 1
        if policy.total_it % policy.policy_freq == 0:
            actor_loss = -policy.critic.Q1(batch.state, policy.actor(batch.state)).mean()
            self._finite("actor_loss", actor_loss, step)
            policy.actor_optimizer.zero_grad(); actor_loss.backward(); policy.actor_optimizer.step()
            self.counters.actor_optimizer_steps += 1
            with torch.no_grad():
                for online, target in zip(policy.critic.parameters(), policy.critic_target.parameters(), strict=True):
                    target.copy_(policy.tau * online + (1.0-policy.tau) * target)
                self.counters.critic_target_updates += 1
                for online, target in zip(policy.actor.parameters(), policy.actor_target.parameters(), strict=True):
                    target.copy_(policy.tau * online + (1.0-policy.tau) * target)
                self.counters.actor_target_updates += 1
        self._check_parameters(step)

    def _evaluate(self, trigger_step: int) -> None:
        self.evaluation_steps.append(trigger_step); self.counters.evaluation_triggers += 1
        env = gym.make(self.run_config.environment_id)
        try:
            for episode in range(self.run_config.evaluation_episodes):
                reset_seed = self.seed + 100 if episode == 0 else None
                state, _ = env.reset(seed=reset_seed) if reset_seed is not None else env.reset()
                self._finite("evaluation_observations", state, trigger_step)
                episode_return, length, terminated, truncated = 0.0, 0, False, False
                while not (terminated or truncated):
                    action = self.base.policy.select_action(np.asarray(state))
                    self._bounded_action(action, trigger_step, "evaluation_actions", env.action_space.low, env.action_space.high)
                    state, reward, terminated, truncated, _ = env.step(action)
                    self._finite("evaluation_observations", state, trigger_step); self._finite("evaluation_rewards", reward, trigger_step)
                    episode_return += float(reward); length += 1
                self._finite("evaluation_returns", episode_return, trigger_step)
                self.evaluations.append(EvaluationEpisode(trigger_step, episode, reset_seed, episode_return, length, bool(terminated), bool(truncated)))
                self.counters.evaluation_episodes += 1
        finally:
            env.close()

    def _environment_state(self) -> dict[str, Any]:
        unwrapped = self.env.unwrapped
        return {"qpos": np.asarray(unwrapped.data.qpos).copy(), "qvel": np.asarray(unwrapped.data.qvel).copy(), "elapsed_steps": getattr(self.env, "_elapsed_steps", None), "env_rng": copy.deepcopy(unwrapped.np_random.bit_generator.state), "action_rng": copy.deepcopy(self.env.action_space.np_random.bit_generator.state), "current_state": None if self.current_state is None else self.current_state.copy(), "episode_reward": self.episode_reward, "episode_steps": self.episode_steps}

    def _restore_environment_state(self, state: dict[str, Any]) -> None:
        self.env.unwrapped.set_state(state["qpos"], state["qvel"])
        if state["elapsed_steps"] is not None:
            setattr(self.env, "_elapsed_steps", int(state["elapsed_steps"]))
        self.env.unwrapped.np_random.bit_generator.state = state["env_rng"]
        self.env.action_space.np_random.bit_generator.state = state["action_rng"]
        self.current_state = None if state["current_state"] is None else np.asarray(state["current_state"]).copy()
        self.episode_reward, self.episode_steps = float(state["episode_reward"]), int(state["episode_steps"])

    def _checkpoint_roundtrip(self) -> tuple[Path, Path, float, bool]:
        count = min(64, self.replay.size)
        if count == 0:
            raise Stage0Failure(self.counters.environment_steps, "checkpoint_test_states", "replay is empty")
        ids = np.linspace(0, self.replay.size-1, num=count, dtype=np.int64)
        states = self.replay.state[ids].copy()
        test_path = self.output_dir / "checkpoint_test_states.npz"
        np.savez(test_path, transition_ids=self.replay.transition_ids[ids], states=states)
        before = np.stack([self.base.policy.select_action(state) for state in states])
        checkpoint = self.output_dir / "base_td3_checkpoint.pt"
        save_checkpoint(checkpoint, base_state=self.base.state_dict(), geometry_state={"branch":"absent"}, replay_state=self.replay.state_dict(), rng_state=self.streams.state_dict(), metadata={"seed":self.seed,"counters":self.counters.__dict__.copy(),"environment":self._environment_state(),"torch_rng_state":torch.get_rng_state(),"numpy_global_rng_state":np.random.get_state()})
        fresh = Stage0Runner(self.root, self.seed, self.output_dir / "restore_scratch", self.run_config, test_mode=self.test_mode)
        try:
            payload = load_checkpoint(checkpoint); fresh.base.load_state_dict(payload["base"]); fresh.replay.load_state_dict(payload["replay"]); fresh.streams.load_state_dict(payload["rng"]); fresh._restore_environment_state(payload["metadata"]["environment"]); torch.set_rng_state(payload["metadata"]["torch_rng_state"]); np.random.set_state(payload["metadata"]["numpy_global_rng_state"])
            for key, value in payload["metadata"]["counters"].items(): setattr(fresh.counters, key, int(value))
            after = np.stack([fresh.base.policy.select_action(state) for state in states])
        finally:
            fresh.close()
        difference = float(np.max(np.abs(before-after))); return checkpoint, test_path, difference, bool(np.array_equal(before,after))

    def run(self) -> Stage0SeedReport:
        started = time.monotonic(); self.output_dir.mkdir(parents=True, exist_ok=True)
        self._evaluate(0)
        state, _ = self.env.reset(seed=self.seed); self.current_state = np.asarray(state)
        self._finite("observations", self.current_state, 0)
        for t in range(self.run_config.environment_steps):
            step = t + 1; self.episode_steps += 1
            if t < self.run_config.start_timesteps:
                action = self.env.action_space.sample()
            else:
                action = self.base.policy.select_action(self.current_state) + self.streams["env_exploration"].normal(0.0, self.max_action*self.run_config.exploration_noise, size=self.action_dim)
                action = np.clip(action, -self.max_action, self.max_action)
            if self.hooks.action_transform is not None: action = self.hooks.action_transform(np.asarray(action), step)
            self._bounded_action(np.asarray(action), step, "training_actions")
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            self._finite("next_observations", next_state, step); self._finite("rewards", reward, step)
            transition_id = self.replay.add(self.current_state, action, next_state, float(reward), bool(terminated), self._stage0_mask_rng, p_mask=0.0)
            self.counters.environment_steps += 1; self.counters.replay_insertions += 1
            self.current_state = np.asarray(next_state); self.episode_reward += float(reward)
            if t >= self.run_config.start_timesteps: self._train_once(step)
            if terminated or truncated:
                self.counters.completed_training_episodes += 1; self.counters.truncated_training_episodes += int(bool(truncated))
                self.current_state, _ = self.env.reset(); self.episode_reward, self.episode_steps = 0.0, 0
                self._finite("observations", self.current_state, step)
            if step % self.run_config.evaluation_frequency == 0: self._evaluate(step)
        checkpoint, test_states, error, exact = self._checkpoint_roundtrip()
        replay_ids_path = self.output_dir / "replay_transition_ids.npy"
        np.save(replay_ids_path, self.replay.transition_ids[:self.replay.size])
        expected = self.run_config.expected_counts(); observed = {**self.counters.__dict__, "replay_size":self.replay.size}
        failures = [f"{key}: expected {value}, observed {observed.get(key)}" for key,value in expected.items() if observed.get(key)!=value]
        if not exact: failures.append(f"checkpoint action mismatch {error}")
        if not self.health.all_finite: failures.append("non-finite value detected")
        if self.health.action_bound_violation_count: failures.append("action bound violation")
        geometry_unchanged = all(self.streams.state_dict()[name] == self.initial_rng_states[name] for name in ("geo_init","geo_mask","geo_subset"))
        if not geometry_unchanged: failures.append("geometry-exclusive RNG consumed")
        report = Stage0SeedReport(self.seed,"PASS" if not failures else "FAIL","cpu",expected,observed,self.counters,self.health,self.evaluation_steps,{str(step):sum(e.trigger_step==step for e in self.evaluations) for step in self.evaluation_steps},self.evaluations,str(checkpoint),str(test_states),str(replay_ids_path),error,exact,self.seed,self.initial_rng_states,self.streams.state_dict(),geometry_unchanged,"training env reset(seed=seed) once; subsequent reset() without reseeding","new eval env per trigger; first episode reset(seed=seed+100), later reset()",int(self.replay.transition_ids[0]) if self.replay.size else None,int(transition_id) if self.replay.size else None,time.monotonic()-started,None if not failures else "; ".join(failures))
        (self.output_dir/"seed_report.json").write_text(json.dumps(report,default=lambda o:o.__dict__,indent=2)+"\n")
        return report

    def failure_report(self, failure: Stage0Failure, elapsed_seconds: float) -> Stage0SeedReport:
        expected = self.run_config.expected_counts(); observed = {**self.counters.__dict__, "replay_size":self.replay.size}
        geometry_unchanged = all(self.streams.state_dict()[name] == self.initial_rng_states[name] for name in ("geo_init","geo_mask","geo_subset"))
        return Stage0SeedReport(self.seed,"FAIL","cpu",expected,observed,self.counters,self.health,self.evaluation_steps,{str(step):sum(e.trigger_step==step for e in self.evaluations) for step in self.evaluation_steps},self.evaluations,"","","",math.inf,False,self.seed,self.initial_rng_states,self.streams.state_dict(),geometry_unchanged,"training env reset(seed=seed) once; subsequent reset() without reseeding","new eval env per trigger; first episode reset(seed=seed+100), later reset()",int(self.replay.transition_ids[0]) if self.replay.size else None,int(self.replay.transition_ids[self.replay.size-1]) if self.replay.size else None,elapsed_seconds,str(failure))

    def close(self) -> None:
        if not self._closed:
            self.env.close(); self._closed=True

    def __enter__(self) -> "Stage0Runner": return self
    def __exit__(self, *_: object) -> None: self.close()


def implementation_commit(root: Path) -> str:
    return subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()

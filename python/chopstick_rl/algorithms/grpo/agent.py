"""GRPO adapted to episodic continuous control (see docs/RL_ALGORITHMS.md)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import discount_returns
from chopstick_rl.networks.continuous_policy import SquashedGaussianPolicy

DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "group_size": 4,
    "clip_epsilon": 0.2,
    "kl_coefficient": 0.02,
    "epochs": 2,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
}


class GRPOAgent(BaseAgent):
    """Group-relative advantage policy optimization from seeded trajectories."""

    name = "grpo"
    action_space_type = "continuous"

    def __init__(
        self,
        observation_dim: int,
        config: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__(observation_dim, config, device)
        settings = dict(DEFAULTS)
        settings.update(self.config)
        self.config = settings
        self.policy = SquashedGaussianPolicy(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=float(settings["learning_rate"])
        )
        self.reference: SquashedGaussianPolicy | None = None
        self.last_loss = 0.0

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample a continuous action."""
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.policy.sample(tensor, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Generate a group of trajectories and optimize on group-relative returns."""
        group_seed = int(seed if seed is not None else np.random.randint(0, 2**31 - 1))
        self.reference = copy.deepcopy(self.policy)
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)

        trajectories: list[dict[str, Any]] = []
        for _ in range(int(self.config["group_size"])):
            observations: list[np.ndarray] = []
            actions: list[np.ndarray] = []
            rewards: list[float] = []
            observation, _ = env.reset(seed=group_seed)
            for _ in range(int(self.config["max_steps"])):
                action = self.act(observation, deterministic=not explore)
                next_observation, reward, terminated, truncated, info = env.step(action)
                observations.append(np.asarray(observation, dtype=np.float32))
                actions.append(np.asarray(action, dtype=np.float32))
                rewards.append(float(reward))
                observation = next_observation
                self.total_steps += 1
                if terminated or truncated:
                    break
            returns = discount_returns(rewards, float(self.config["gamma"]))
            trajectories.append(
                {
                    "observations": observations,
                    "actions": actions,
                    "returns": returns,
                    "reward": float(sum(rewards)),
                    "success": bool(info.get("catch_success", False)),
                    "fuel_used": float(info.get("fuel_used", 0.0)),
                    "position_error": float(info.get("position_error", 0.0)),
                    "relative_velocity": float(info.get("relative_velocity", 0.0)),
                }
            )

        self.update(trajectories)
        self.episodes += len(trajectories)
        return {
            "episode_reward": float(np.mean([item["reward"] for item in trajectories])),
            "steps": sum(len(item["actions"]) for item in trajectories),
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": any(item["success"] for item in trajectories),
            "fuel_used": float(np.mean([item["fuel_used"] for item in trajectories])),
            "position_error": float(
                np.mean([item["position_error"] for item in trajectories])
            ),
            "relative_velocity": float(
                np.mean([item["relative_velocity"] for item in trajectories])
            ),
        }

    def update(self, trajectories: list[dict[str, Any]]) -> float:
        """Clipped group-relative objective with a KL penalty to the reference."""
        if self.reference is None or not trajectories:
            return 0.0
        group_returns = np.concatenate([item["returns"] for item in trajectories])
        mean = float(group_returns.mean())
        std = float(group_returns.std()) + 1e-8

        observations = torch.as_tensor(
            np.concatenate([item["observations"] for item in trajectories]),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            np.concatenate([item["actions"] for item in trajectories]),
            dtype=torch.float32,
            device=self.device,
        )
        advantages = torch.as_tensor(
            np.concatenate([(item["returns"] - mean) / std for item in trajectories]),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            reference_log_prob = self.reference.log_prob(observations, actions)

        for _ in range(int(self.config["epochs"])):
            current_log_prob = self.policy.log_prob(observations, actions)
            ratio = torch.exp(current_log_prob - reference_log_prob)
            clip = float(self.config["clip_epsilon"])
            surrogate = torch.min(
                ratio * advantages,
                torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages,
            ).mean()
            delta = reference_log_prob - current_log_prob
            kl_estimate = (torch.exp(delta) - 1.0 - delta).mean()
            loss = -surrogate + float(self.config["kl_coefficient"]) * kl_estimate
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
            self.optimizer.step()
            self.last_loss = float(loss.item())
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {"policy": self.policy.state_dict()}

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.policy.load_state_dict(state["policy"])

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        return {"optimizer": self.optimizer.state_dict()}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

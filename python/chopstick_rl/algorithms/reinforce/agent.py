"""REINFORCE: Monte Carlo policy gradient with an optional learned baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import discount_returns
from chopstick_rl.networks.continuous_policy import SquashedGaussianPolicy
from chopstick_rl.networks.mlp import ValueNetwork

DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "entropy_coefficient": 0.01,
    "use_baseline": False,
    "normalize_returns": True,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
}


class REINFORCEAgent(BaseAgent):
    """Episodic policy gradient over the continuous eight-channel controller."""

    name = "reinforce"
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
        self.baseline: ValueNetwork | None = None
        self.baseline_optimizer: torch.optim.Optimizer | None = None
        if settings["use_baseline"]:
            self.baseline = ValueNetwork(
                self.observation_dim, settings["hidden_sizes"]
            ).to(self.device)
            self.baseline_optimizer = torch.optim.Adam(
                self.baseline.parameters(), lr=float(settings["learning_rate"])
            )
        self.last_loss = 0.0

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample a continuous action."""
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.policy.sample(tensor, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy()

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect a full trajectory, then perform one Monte Carlo update."""
        observations: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        rewards: list[float] = []
        observation, _ = env.reset(seed=seed)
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

        self.update(observations, actions, rewards)
        self.episodes += 1
        return {
            "episode_reward": float(sum(rewards)),
            "steps": len(rewards),
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def update(
        self,
        observations: list[np.ndarray],
        actions: list[np.ndarray],
        rewards: list[float],
    ) -> float:
        """Monte Carlo policy-gradient step."""
        if not rewards:
            return 0.0
        observation_tensor = torch.as_tensor(
            np.stack(observations), dtype=torch.float32, device=self.device
        )
        action_tensor = torch.as_tensor(
            np.stack(actions), dtype=torch.float32, device=self.device
        )
        returns = torch.as_tensor(
            discount_returns(rewards, float(self.config["gamma"])),
            dtype=torch.float32,
            device=self.device,
        )
        if self.config["normalize_returns"] and returns.numel() > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        if self.baseline is not None:
            values = self.baseline(observation_tensor).squeeze(-1)
            advantages = returns - values.detach()
            value_loss = torch.nn.functional.mse_loss(values, returns)
        else:
            advantages = returns
            value_loss = torch.tensor(0.0, device=self.device)

        if self.baseline is not None and self.baseline_optimizer is not None:
            self.baseline_optimizer.zero_grad()
            value_loss.backward(retain_graph=True)
            self.baseline_optimizer.step()

        log_probabilities = self.policy.log_prob(observation_tensor, action_tensor)
        policy_loss = -(log_probabilities * advantages).mean()
        entropy = self.policy.entropy(observation_tensor)
        loss = policy_loss - float(self.config["entropy_coefficient"]) * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.optimizer.step()
        self.last_loss = float(loss.item())
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        state = {"policy": self.policy.state_dict()}
        if self.baseline is not None:
            state["baseline"] = self.baseline.state_dict()
        return state

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.policy.load_state_dict(state["policy"])
        if self.baseline is not None and "baseline" in state:
            self.baseline.load_state_dict(state["baseline"])

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        state: dict[str, Any] = {"optimizer": self.optimizer.state_dict()}
        if self.baseline_optimizer is not None:
            state["baseline_optimizer"] = self.baseline_optimizer.state_dict()
        return state

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if self.baseline_optimizer is not None and "baseline_optimizer" in state:
            self.baseline_optimizer.load_state_dict(state["baseline_optimizer"])

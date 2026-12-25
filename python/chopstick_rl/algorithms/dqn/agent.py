"""DQN: independent PyTorch implementation with replay and a target network."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import ReplayBuffer, Transition, as_tensor

DEFAULTS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay": 0.9995,
    "target_sync_steps": 500,
    "buffer_size": 50000,
    "batch_size": 64,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
    "discrete_actions": 6561,
}


class DQNAgent(BaseAgent):
    """Deep Q-Network over the documented 3^8 = 6561-action grid."""

    name = "dqn"
    action_space_type = "discrete"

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
        self.action_count = int(settings["discrete_actions"])
        self.action_size = self.action_count

        self.q_network = nn.Sequential(
            self._build_mlp(
                self.observation_dim, self.action_count, settings["hidden_sizes"]
            )
        ).to(self.device)
        self.target_network = copy.deepcopy(self.q_network)
        self.optimizer = torch.optim.Adam(
            self.q_network.parameters(), lr=float(settings["learning_rate"])
        )
        self.buffer = ReplayBuffer(int(settings["buffer_size"]))
        self.epsilon = float(settings["epsilon_start"])
        self.last_loss = 0.0

    @staticmethod
    def _build_mlp(input_dim: int, output_dim: int, hidden: tuple[int, ...]) -> nn.Module:
        from chopstick_rl.networks.mlp import MLP

        return MLP(input_dim, output_dim, hidden)

    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Epsilon-greedy action selection."""
        if not deterministic and random.random() < self.epsilon:
            return random.randrange(self.action_count)
        with torch.no_grad():
            q_values = self.q_network(as_tensor(observation).to(self.device))
        return int(torch.argmax(q_values, dim=-1).item())

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one episode and update after every transition."""
        observation, _ = env.reset(seed=seed)
        episode_reward = 0.0
        steps = 0
        info: dict[str, Any] = {}
        for _ in range(int(self.config["max_steps"])):
            action = self.act(observation, deterministic=not explore)
            next_observation, reward, terminated, truncated, info = env.step(action)
            self.buffer.add(
                Transition(
                    observation=np.asarray(observation, dtype=np.float32),
                    action=action,
                    reward=float(reward),
                    next_observation=np.asarray(next_observation, dtype=np.float32),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    info=info,
                )
            )
            episode_reward += float(reward)
            observation = next_observation
            steps += 1
            self.total_steps += 1
            if len(self.buffer) >= int(self.config["batch_size"]):
                self.update()
            if terminated or truncated:
                break
        self.episodes += 1
        return {
            "episode_reward": episode_reward,
            "steps": steps,
            "epsilon": self.epsilon,
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def update(self) -> float:
        """One Bellman/Huber optimization step."""
        batch = self.buffer.sample(int(self.config["batch_size"]))
        observations = torch.as_tensor(
            np.stack([item.observation for item in batch]), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            [int(item.action) for item in batch], dtype=torch.long, device=self.device
        )
        rewards = torch.as_tensor(
            [item.reward for item in batch], dtype=torch.float32, device=self.device
        )
        next_observations = torch.as_tensor(
            np.stack([item.next_observation for item in batch]), dtype=torch.float32, device=self.device
        )
        # Truncation is a time limit, not a terminal MDP state, so bootstrap
        # through it. Only true termination removes the next-state value.
        dones = torch.as_tensor(
            [item.terminated for item in batch],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            next_q = self.target_network(next_observations).max(dim=-1).values
            targets = rewards + float(self.config["gamma"]) * (1.0 - dones) * next_q

        predictions = self.q_network(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.optimizer.step()

        if self.total_steps % int(self.config["target_sync_steps"]) == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        self.epsilon = max(
            float(self.config["epsilon_end"]),
            self.epsilon * float(self.config["epsilon_decay"]),
        )
        self.last_loss = float(loss.item())
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "epsilon": self.epsilon,
        }

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.q_network.load_state_dict(state["q_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.epsilon = float(state.get("epsilon", self.epsilon))

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        return {"optimizer": self.optimizer.state_dict()}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

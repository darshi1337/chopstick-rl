"""AlphaZero-inspired MCTS adapted to discretized rocket control.

This is NOT an unmodified AlphaZero: there is no adversary, transitions are
stochastic, actions are discretized from a continuous controller, and inner tree
nodes use a learned dynamics model. See docs/RL_ALGORITHMS.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import ReplayBuffer, Transition, discount_returns
from chopstick_rl.environment.chopstick_env import DISCRETE_ACTIONS, decode_discrete_action
from chopstick_rl.environment.unity_bridge import ACTION_SIZE
from chopstick_rl.networks.mlp import MLP

DEFAULTS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "gamma": 0.99,
    "mcts_simulations": 12,
    "mcts_depth": 4,
    "max_children": 32,
    "cpuct": 1.5,
    "temperature": 1.0,
    "dirichlet_alpha": 0.3,
    "dirichlet_fraction": 0.05,
    "train_epochs": 3,
    "hidden_sizes": (128, 128),
    "model_warmup_steps": 100,
    "model_train_epochs": 3,
    "buffer_size": 20000,
    "max_steps": 2000,
}


class PolicyValueNetwork(nn.Module):
    """Policy logits over the discrete grid plus a scalar state value."""

    def __init__(self, observation_dim: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.backbone = MLP(observation_dim, hidden_sizes[-1], hidden_sizes[:-1] or (128,))
        self.policy_head = nn.Linear(hidden_sizes[-1], DISCRETE_ACTIONS)
        self.value_head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (action logits, value estimate)."""
        features = self.backbone(observation)
        return self.policy_head(features), self.value_head(features).squeeze(-1)


class DynamicsNetwork(nn.Module):
    """Deterministic delta model used only for MCTS inner nodes."""

    def __init__(self, observation_dim: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.network = MLP(observation_dim + ACTION_SIZE, observation_dim, hidden_sizes)

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict the next normalized observation."""
        return observation + self.network(torch.cat([observation, action], dim=-1))


@dataclass
class Node:
    """One MCTS node."""

    prior: float
    visit_count: int = 0
    q_value: float = 0.0
    children: dict[int, Node] = field(default_factory=dict)


class AlphaZeroAgent(BaseAgent):
    """Self-generated MCTS targets train a policy-value network."""

    name = "alphazero"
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
        self.action_size = DISCRETE_ACTIONS
        self.network = PolicyValueNetwork(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=float(settings["learning_rate"])
        )
        self.dynamics = DynamicsNetwork(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.dynamics_optimizer = torch.optim.Adam(
            self.dynamics.parameters(), lr=float(settings["learning_rate"])
        )
        self.transitions = ReplayBuffer(int(settings["buffer_size"]))
        self.training_data: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.search_steps = 0
        self.model_steps = 0
        self.last_loss = 0.0

    def _policy(self, observation: np.ndarray) -> np.ndarray:
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.network(tensor)
        return torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    def act(self, observation: np.ndarray, deterministic: bool = False) -> int:
        """Run MCTS at the root and sample from its visit distribution."""
        root_policy = self._policy(observation)
        # The persisted real-step counter makes MCTS available after a
        # checkpoint restore even though the replay buffer is not serialized.
        if self.total_steps < int(self.config["model_warmup_steps"]):
            probabilities = root_policy
        else:
            probabilities = self._search(observation, root_policy, deterministic)
        if deterministic:
            return int(np.argmax(probabilities))
        return int(np.random.choice(DISCRETE_ACTIONS, p=probabilities))

    def _candidate_actions(self, policy: np.ndarray) -> list[int]:
        """Top-K prior actions; full branching is intractable at 6561 actions."""
        count = min(int(self.config["max_children"]), DISCRETE_ACTIONS)
        if count >= DISCRETE_ACTIONS:
            return list(range(DISCRETE_ACTIONS))
        selected = np.argsort(-policy, kind="stable")[:count]
        return sorted(int(index) for index in selected)

    def _children_from_policy(self, policy: np.ndarray) -> dict[int, Node]:
        """Create child nodes for the top prior actions, renormalized."""
        actions = self._candidate_actions(policy)
        priors = np.maximum(policy[actions], 1e-8)
        priors = priors / priors.sum()
        return {
            action: Node(prior=float(prior))
            for action, prior in zip(actions, priors)
        }

    def _select_action(self, node: Node) -> int:
        """PUCT selection over expanded children."""
        cpuct = float(self.config["cpuct"])
        indices = list(node.children.keys())
        scores = np.array(
            [
                child.q_value
                + cpuct
                * child.prior
                * math.sqrt(float(node.visit_count))
                / (1.0 + child.visit_count)
                for child in node.children.values()
            ]
        )
        return int(indices[int(np.argmax(scores))])

    def _search(
        self, observation: np.ndarray, root_policy: np.ndarray, deterministic: bool
    ) -> np.ndarray:
        """Depth-limited MCTS with top-K expansion and the learned model."""
        root = Node(prior=1.0, visit_count=1)
        root.children = self._children_from_policy(root_policy)
        if not deterministic:
            noise = np.random.dirichlet(
                np.full(len(root.children), float(self.config["dirichlet_alpha"]))
            )
            fraction = float(self.config["dirichlet_fraction"])
            for position, index in enumerate(list(root.children.keys())):
                node = root.children[index]
                node.prior = (1 - fraction) * node.prior + fraction * float(noise[position])

        for _ in range(int(self.config["mcts_simulations"])):
            node = root
            state = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            path: list[tuple[Node, int]] = []
            value: float | None = None
            for _ in range(int(self.config["mcts_depth"])):
                if not node.children:
                    with torch.no_grad():
                        logits, leaf_value = self.network(state)
                    policy = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                    node.children = self._children_from_policy(policy)
                    value = float(leaf_value.item())
                    break
                action_index = self._select_action(node)
                path.append((node, action_index))
                node = node.children[action_index]
                with torch.no_grad():
                    physical = decode_discrete_action(action_index)
                    action_tensor = torch.as_tensor(
                        physical, dtype=torch.float32, device=self.device
                    )
                    state = self.dynamics(state, action_tensor.unsqueeze(0))
                self.model_steps += 1
                if state[0, 1].item() < 0.0:
                    break

            if value is None:
                with torch.no_grad():
                    _, leaf_value = self.network(state.detach())
                    value = float(leaf_value.item())
            for parent, action_index in path:
                child = parent.children[action_index]
                child.q_value = (
                    child.q_value * child.visit_count + value
                ) / (child.visit_count + 1)
                child.visit_count += 1
                parent.visit_count += 1
            root.visit_count += 1
            self.search_steps += 1

        counts = np.zeros(DISCRETE_ACTIONS, dtype=np.float32)
        for index, child in root.children.items():
            counts[index] = child.visit_count
        temperature = max(0.1, float(self.config["temperature"]))
        powered = np.power(counts, 1.0 / temperature)
        total = powered.sum()
        return powered / total if total > 0 else root_policy

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Generate self-play-like data through MCTS, then train policy-value."""
        search_start = self.search_steps
        model_start = self.model_steps
        observation, _ = env.reset(seed=seed)
        observations: list[np.ndarray] = []
        policies: list[np.ndarray] = []
        rewards: list[float] = []
        info: dict[str, Any] = {}
        for _ in range(int(self.config["max_steps"])):
            root_policy = self._policy(observation)
            search_policy = (
                self._search(observation, root_policy, not explore)
                if self.total_steps >= int(self.config["model_warmup_steps"])
                else root_policy
            )
            action = int(np.argmax(search_policy)) if not explore else int(
                np.random.choice(DISCRETE_ACTIONS, p=search_policy)
            )
            physical = decode_discrete_action(action)
            next_observation, reward, terminated, truncated, info = env.step(action)
            observations.append(np.asarray(observation, dtype=np.float32))
            policies.append(search_policy.astype(np.float32))
            rewards.append(float(reward))
            self.transitions.add(
                Transition(
                    observation=np.asarray(observation, dtype=np.float32),
                    action=physical,
                    reward=float(reward),
                    next_observation=np.asarray(next_observation, dtype=np.float32),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    info=info,
                )
            )
            observation = next_observation
            self.total_steps += 1
            if terminated or truncated:
                break

        if rewards:
            returns = discount_returns(rewards, float(self.config["gamma"]))
            self.training_data.extend(zip(observations, policies, returns))
        self.train_network()
        self.train_dynamics()
        self.episodes += 1
        return {
            "episode_reward": float(sum(rewards)),
            "steps": len(rewards),
            "search_steps": self.search_steps - search_start,
            "model_steps": self.model_steps - model_start,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def train_network(self) -> float:
        """Fit policy to MCTS visit counts and value to realized returns."""
        if not self.training_data:
            return 0.0
        observations = torch.as_tensor(
            np.stack([item[0] for item in self.training_data]), dtype=torch.float32, device=self.device
        )
        targets = torch.as_tensor(
            np.stack([item[1] for item in self.training_data]), dtype=torch.float32, device=self.device
        )
        values = torch.as_tensor(
            [item[2] for item in self.training_data], dtype=torch.float32, device=self.device
        )
        for _ in range(int(self.config["train_epochs"])):
            logits, predicted_values = self.network(observations)
            policy_loss = -(targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            value_loss = torch.nn.functional.mse_loss(predicted_values, values)
            loss = policy_loss + value_loss
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 10.0)
            self.optimizer.step()
            self.last_loss = float(loss.item())
        self.training_data.clear()
        return self.last_loss

    def train_dynamics(self) -> float:
        """Supervised fit of the model used inside MCTS."""
        if len(self.transitions) < 2:
            return 0.0
        batch = self.transitions.sample(min(64, len(self.transitions)))
        observations = torch.as_tensor(
            np.stack([item.observation for item in batch]), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            np.stack([np.asarray(item.action, dtype=np.float32) for item in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        targets = torch.as_tensor(
            np.stack([item.next_observation for item in batch]), dtype=torch.float32, device=self.device
        )
        last_loss = 0.0
        for _ in range(int(self.config["model_train_epochs"])):
            predictions = self.dynamics(observations, actions)
            loss = torch.nn.functional.mse_loss(predictions, targets)
            self.dynamics_optimizer.zero_grad()
            loss.backward()
            self.dynamics_optimizer.step()
            last_loss = float(loss.item())
        return last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {
            "network": self.network.state_dict(),
            "dynamics": self.dynamics.state_dict(),
        }

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.network.load_state_dict(state["network"])
        self.dynamics.load_state_dict(state["dynamics"])

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        return {
            "optimizer": self.optimizer.state_dict(),
            "dynamics_optimizer": self.dynamics_optimizer.state_dict(),
        }

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])
        if "dynamics_optimizer" in state:
            self.dynamics_optimizer.load_state_dict(state["dynamics_optimizer"])

"""PETS: probabilistic dynamics ensemble + CEM model-predictive control."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import ReplayBuffer, Transition
from chopstick_rl.environment.unity_bridge import ACTION_SIZE
from chopstick_rl.networks.mlp import MLP

DEFAULTS: dict[str, Any] = {
    "ensemble_size": 5,
    "hidden_sizes": (128, 128),
    "learning_rate": 1e-3,
    "horizon": 10,
    "cem_samples": 64,
    "cem_elites": 8,
    "cem_iterations": 3,
    "cem_initial_std": 0.5,
    "model_warmup_steps": 200,
    "model_train_interval": 100,
    "model_epochs": 5,
    "model_batch_size": 128,
    "buffer_size": 50000,
    "max_steps": 2000,
}


class DynamicsModel(nn.Module):
    """Probabilistic model of the normalized observation delta."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_sizes: tuple[int, ...]) -> None:
        super().__init__()
        self.backbone = MLP(observation_dim + action_dim, observation_dim * 2, hidden_sizes)

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean delta, log standard deviation)."""
        output = self.backbone(torch.cat([observation, action], dim=-1))
        mean, log_std = output.chunk(2, dim=-1)
        return mean, log_std


class PETSAgent(BaseAgent):
    """Plans through learned dynamics; imagined steps are counted separately."""

    name = "pets"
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
        self.models = [
            DynamicsModel(
                self.observation_dim, ACTION_SIZE, settings["hidden_sizes"]
            ).to(self.device)
            for _ in range(int(settings["ensemble_size"]))
        ]
        self.optimizers = [
            torch.optim.Adam(model.parameters(), lr=float(settings["learning_rate"]))
            for model in self.models
        ]
        self.buffer = ReplayBuffer(int(settings["buffer_size"]))
        self.model_steps = 0
        self.last_loss = 0.0

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Plan with CEM over the learned model, or use a warm-up heuristic."""
        # Use the persisted step counter, not the in-memory replay buffer, so a
        # resumed or evaluated checkpoint still plans with its trained model.
        if self.total_steps < int(self.config["model_warmup_steps"]):
            return np.array([0.5] + [0.0] * (ACTION_SIZE - 1), dtype=np.float32)
        horizon = int(self.config["horizon"])
        mean = torch.zeros(horizon, ACTION_SIZE, device=self.device)
        mean[..., 0] = 0.5  # start CEM near hover throttle
        std = torch.full(
            (horizon, ACTION_SIZE), float(self.config["cem_initial_std"]), device=self.device
        )
        best_sequence = mean
        if deterministic:
            # Evaluation is deterministic: use the candidate mean and the model
            # mean, with no CEM resampling and no imagined process noise.
            candidate = mean.unsqueeze(0)
            candidate[..., 0] = candidate[..., 0].clamp(0.0, 1.0)
            candidate[..., 1:] = candidate[..., 1:].clamp(-1.0, 1.0)
            self._score_sequences(observation, candidate, stochastic=False)
            return candidate[0, 0].detach().cpu().numpy().astype(np.float32)
        for _ in range(int(self.config["cem_iterations"])):
            noise = torch.randn(
                int(self.config["cem_samples"]), horizon, ACTION_SIZE, device=self.device
            )
            sequences = mean + std * noise
            sequences[..., 0] = sequences[..., 0].clamp(0.0, 1.0)
            sequences[..., 1:] = sequences[..., 1:].clamp(-1.0, 1.0)
            scores = self._score_sequences(observation, sequences, stochastic=True)
            elite_count = min(int(self.config["cem_elites"]), scores.numel())
            elite_indices = torch.topk(scores, elite_count).indices
            elites = sequences[elite_indices]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0, unbiased=False) + 1e-3
            best_sequence = elites[torch.argmax(scores[elite_indices])]
        return best_sequence[0].detach().cpu().numpy().astype(np.float32)

    def _score_sequences(
        self,
        observation: np.ndarray,
        sequences: torch.Tensor,
        *,
        stochastic: bool = True,
    ) -> torch.Tensor:
        """Roll out candidate sequences through one ensemble member."""
        state = torch.as_tensor(observation, dtype=torch.float32, device=self.device)
        state = state.unsqueeze(0).expand(sequences.shape[0], -1)
        scores = torch.zeros(sequences.shape[0], device=self.device)
        for step in range(sequences.shape[1]):
            index = np.random.randint(len(self.models)) if stochastic else 0
            model = self.models[index]
            with torch.no_grad():
                mean, log_std = model(state, sequences[:, step])
                state = state + mean
                if stochastic:
                    state = state + torch.exp(log_std) * torch.randn_like(mean)
            self.model_steps += int(sequences.shape[0])
            target = state[:, 14:17]
            position = state[:, 0:3]
            distance = torch.linalg.norm(position - target, dim=-1)
            control_cost = sequences[:, step, 0].abs() * 0.01
            scores = scores - distance - control_cost
        return scores

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Interact with Unity, train the ensemble and replan every step."""
        model_start = self.model_steps
        observation, _ = env.reset(seed=seed)
        episode_reward = 0.0
        steps = 0
        info: dict[str, Any] = {}
        for _ in range(int(self.config["max_steps"])):
            action = self.act(observation, deterministic=not explore)
            if explore:
                action = action + np.random.normal(0, 0.05, size=ACTION_SIZE)
                action[0] = np.clip(action[0], 0.0, 1.0)
                action[1:] = np.clip(action[1:], -1.0, 1.0)
            next_observation, reward, terminated, truncated, info = env.step(action)
            self.buffer.add(
                Transition(
                    observation=np.asarray(observation, dtype=np.float32),
                    action=np.asarray(action, dtype=np.float32),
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
            if self.total_steps % int(self.config["model_train_interval"]) == 0:
                self.train_model()
            if terminated or truncated:
                break
        self.episodes += 1
        return {
            "episode_reward": episode_reward,
            "steps": steps,
            "model_steps": self.model_steps - model_start,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def train_model(self) -> float:
        """Fit each ensemble member with Gaussian NLL on observed deltas."""
        if len(self.buffer) < 2:
            return 0.0
        batch = self.buffer.sample(min(int(self.config["model_batch_size"]), len(self.buffer)))
        observations = torch.as_tensor(
            np.stack([item.observation for item in batch]), dtype=torch.float32, device=self.device
        )
        actions = torch.as_tensor(
            np.stack([np.asarray(item.action, dtype=np.float32) for item in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        targets = torch.as_tensor(
            np.stack([item.next_observation - item.observation for item in batch]),
            dtype=torch.float32,
            device=self.device,
        )
        losses: list[float] = []
        for model, optimizer in zip(self.models, self.optimizers):
            for _ in range(int(self.config["model_epochs"])):
                mean, log_std = model(observations, actions)
                std = torch.exp(log_std).clamp(min=1e-4)
                loss = (((targets - mean) / std).pow(2) / 2.0 + log_std).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                losses.append(float(loss.item()))
        self.last_loss = float(np.mean(losses)) if losses else 0.0
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {"models": [model.state_dict() for model in self.models]}

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        for model, model_state in zip(self.models, state["models"]):
            model.load_state_dict(model_state)

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        for opt, opt_state in zip(self.optimizers, state.get("optimizers", [])):
            opt.load_state_dict(opt_state)

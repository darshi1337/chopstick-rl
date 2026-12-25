"""PPO: clipped surrogate objective, GAE, value loss and entropy bonus."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import RolloutBuffer
from chopstick_rl.networks.continuous_policy import ACTION_DIM, SquashedGaussianPolicy
from chopstick_rl.networks.mlp import ValueNetwork

REPO_ROOT = Path(__file__).resolve().parents[4]

DEFAULTS: dict[str, Any] = {
    "learning_rate": 3e-4,
    "gamma": 0.999,
    "gae_lambda": 0.98,
    "clip_epsilon": 0.2,
    "value_coefficient": 0.5,
    "entropy_coefficient": 0.01,
    "epochs": 4,
    "minibatch_size": 64,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
    "log_std_init": -0.5,
    "action_scale": None,
    "zero_init_policy": False,
    "max_grad_norm": 10.0,
    "observation_scale": None,
    "init_checkpoint": None,
    "bc_coefficient": 0.0,
    "reward_scale": 1.0,
}


class PPOAgent(BaseAgent):
    """Standard actor-critic PPO over continuous controls."""

    name = "ppo"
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
            self.observation_dim,
            settings["hidden_sizes"],
            log_std_init=settings["log_std_init"],
            action_scale=settings["action_scale"],
        ).to(self.device)
        if settings.get("zero_init_policy", False):
            last_layer = self.policy.mean_net.network[-1]
            with torch.no_grad():
                last_layer.weight.zero_()
                last_layer.bias.zero_()
        self.value_network = ValueNetwork(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value_network.parameters()),
            lr=float(settings["learning_rate"]),
        )
        self.buffer = RolloutBuffer()
        self.last_loss = 0.0

        scale = settings.get("observation_scale")
        if scale is not None:
            values = [float(value) for value in scale]
            if len(values) != self.observation_dim:
                raise ValueError(
                    f"observation_scale must have {self.observation_dim} values, got {len(values)}"
                )
            self.observation_scale = torch.tensor(values, dtype=torch.float32, device=self.device)
        else:
            self.observation_scale = None

        self.reference_mean_net = None
        init_checkpoint = settings.get("init_checkpoint")
        if init_checkpoint:
            checkpoint_path = Path(init_checkpoint)
            if not checkpoint_path.is_absolute() and not checkpoint_path.exists():
                packaged_checkpoint = (
                    Path(__file__).resolve().parents[2]
                    / "checkpoints"
                    / checkpoint_path.name
                )
                if packaged_checkpoint.is_file():
                    checkpoint_path = packaged_checkpoint
                else:
                    checkpoint_path = REPO_ROOT / checkpoint_path
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            networks = state.get("networks", state)
            if "policy" in networks:
                self.policy.load_state_dict(networks["policy"], strict=False)
                imported_scale = state.get("action_scale", networks.get("action_scale"))
                if imported_scale is not None and settings.get("action_scale") is not None:
                    old_scale = torch.as_tensor(imported_scale, dtype=torch.float32, device=self.device)
                    new_scale = torch.as_tensor(settings["action_scale"], dtype=torch.float32, device=self.device)
                    if old_scale.shape == (ACTION_DIM,) and new_scale.shape == (ACTION_DIM,):
                        # Preserve the checkpoint's small-signal output while
                        # changing the physical authority of each control channel.
                        ratio = old_scale / new_scale
                        last_layer = self.policy.mean_net.network[-1]
                        with torch.no_grad():
                            last_layer.weight.mul_(ratio.unsqueeze(1))
                            last_layer.bias.mul_(ratio)
                self.reference_mean_net = copy.deepcopy(self.policy.mean_net).to(self.device)
                self.reference_mean_net.eval()
                for parameter in self.reference_mean_net.parameters():
                    parameter.requires_grad_(False)
            value_state = networks.get("value_network", networks.get("value"))
            if value_state is not None:
                self.value_network.load_state_dict(value_state)
            # Re-apply configured exploration std after loading BC weights: the
            # demonstration checkpoint stores a std suited to cloning, not PPO.
            log_std = settings["log_std_init"]
            if isinstance(log_std, (list, tuple)):
                values = torch.tensor([float(value) for value in log_std], dtype=torch.float32)
            else:
                values = torch.full((ACTION_DIM,), float(log_std), dtype=torch.float32)
            with torch.no_grad():
                self.policy.log_std.copy_(values.to(self.device))

    def _scaled_tensor(self, observation: np.ndarray) -> torch.Tensor:
        tensor = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        if self.observation_scale is not None:
            tensor = tensor * self.observation_scale
        return tensor

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample an action and cache its value estimate."""
        tensor = self._scaled_tensor(observation)
        with torch.no_grad():
            action, _ = self.policy.sample(tensor, deterministic=deterministic)
            self._last_value = float(self.value_network(tensor).item())
        return action.squeeze(0).cpu().numpy()

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one trajectory and run multiple optimization epochs."""
        self.buffer.clear()
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        episode_reward = 0.0
        reward_scale = float(self.config.get("reward_scale", 1.0))
        for _ in range(int(self.config["max_steps"])):
            action = self.act(observation, deterministic=not explore)
            tensor = self._scaled_tensor(observation)
            action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                log_probability = float(self.policy.log_prob(tensor, action_tensor).item())
            next_observation, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            self.buffer.add(
                observation,
                action,
                log_probability,
                float(reward) * reward_scale,
                self._last_value,
                bool(terminated),
            )
            observation = next_observation
            self.total_steps += 1
            if terminated or truncated:
                break

        # Terminals have zero value. On truncation, bootstrap from the value of
        # the actual final observation, not from the observation before the step.
        last_value = 0.0
        if truncated and not terminated and self.buffer.rewards:
            final_tensor = self._scaled_tensor(observation)
            with torch.no_grad():
                last_value = float(self.value_network(final_tensor).item())
        if self.buffer.rewards:
            self.buffer.compute_gae(
                last_value,
                float(self.config["gamma"]),
                float(self.config["gae_lambda"]),
            )
            self.update()
        self.episodes += 1
        return {
            "episode_reward": float(episode_reward),
            "steps": len(self.buffer.rewards),
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def update(self) -> float:
        """Clipped surrogate optimization over minibatches."""
        data = self.buffer.tensors()
        observations = data["observations"].to(self.device)
        actions = data["actions"].to(self.device)
        old_log_probabilities = data["log_probabilities"].to(self.device)
        advantages = data["advantages"].to(self.device)
        returns = data["returns"].to(self.device)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        minibatch = max(1, int(self.config["minibatch_size"]))
        batch_count = observations.shape[0]
        for _ in range(int(self.config["epochs"])):
            order = torch.randperm(batch_count, device=self.device)
            for start in range(0, batch_count, minibatch):
                indices = order[start : start + minibatch]
                obs_batch = observations[indices]
                act_batch = actions[indices]
                old_batch = old_log_probabilities[indices]
                adv_batch = advantages[indices]
                ret_batch = returns[indices]

                log_probabilities = self.policy.log_prob(obs_batch, act_batch)
                log_ratio = torch.clamp(log_probabilities - old_batch, -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                clip = float(self.config["clip_epsilon"])
                surrogate = torch.min(
                    ratio * adv_batch,
                    torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv_batch,
                ).mean()
                values = self.value_network(obs_batch).squeeze(-1)
                value_loss = torch.nn.functional.mse_loss(values, ret_batch)
                entropy = self.policy.entropy(obs_batch)
                loss = (
                    -surrogate
                    + float(self.config["value_coefficient"]) * value_loss
                    - float(self.config["entropy_coefficient"]) * entropy
                )
                bc_coefficient = float(self.config.get("bc_coefficient", 0.0))
                if bc_coefficient and self.reference_mean_net is not None:
                    mean = self.policy.mean_net(obs_batch)
                    with torch.no_grad():
                        reference = self.reference_mean_net(obs_batch)
                    loss = loss + bc_coefficient * F.mse_loss(mean, reference)
                self.optimizer.zero_grad()
                loss.backward()
                max_grad_norm = float(self.config.get("max_grad_norm", 10.0))
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), max_grad_norm)
                self.optimizer.step()
                self.last_loss = float(loss.item())
        return self.last_loss

    def networks_state(self) -> dict[str, Any]:
        """Return checkpoint state."""
        return {
            "policy": self.policy.state_dict(),
            "value_network": self.value_network.state_dict(),
        }

    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore checkpoint state."""
        self.policy.load_state_dict(state["policy"])
        self.value_network.load_state_dict(state["value_network"])

    def optimizers_state(self) -> dict[str, Any]:
        """Return optimizer checkpoint state."""
        return {"optimizer": self.optimizer.state_dict()}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "optimizer" in state:
            self.optimizer.load_state_dict(state["optimizer"])

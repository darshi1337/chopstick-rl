"""TRPO: trust-region policy optimization with conjugate gradient and line search."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import RolloutBuffer
from chopstick_rl.networks.continuous_policy import SquashedGaussianPolicy
from chopstick_rl.networks.mlp import ValueNetwork

DEFAULTS: dict[str, Any] = {
    "learning_rate": 1e-3,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "max_kl": 0.01,
    "damping": 0.1,
    "cg_iterations": 10,
    "line_search_steps": 10,
    "value_epochs": 5,
    "hidden_sizes": (128, 128),
    "max_steps": 2000,
}


class TRPOAgent(BaseAgent):
    """Actor-critic TRPO; the KL constraint is checked, not assumed."""

    name = "trpo"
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
        self.value_network = ValueNetwork(
            self.observation_dim, settings["hidden_sizes"]
        ).to(self.device)
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(), lr=float(settings["learning_rate"])
        )
        self.buffer = RolloutBuffer()
        self.measured_kl = 0.0
        self.last_loss = 0.0

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sample a continuous action."""
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.policy.sample(tensor, deterministic=deterministic)
            value = self.value_network(tensor)
        self._last_value = float(value.item())
        return action.squeeze(0).cpu().numpy()

    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one trajectory and perform a trust-region update."""
        self.buffer.clear()
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        for _ in range(int(self.config["max_steps"])):
            action = self.act(observation, deterministic=not explore)
            observation_tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                log_probability = self.policy.log_prob(observation_tensor, action_tensor).item()
            next_observation, reward, terminated, truncated, info = env.step(action)
            self.buffer.add(
                observation,
                action,
                log_probability,
                float(reward),
                self._last_value,
                bool(terminated),
            )
            observation = next_observation
            self.total_steps += 1
            if terminated or truncated:
                break

        # Bootstrap from the actual final observation on truncation; terminals
        # have zero value. The value cached by act() belongs to the previous state.
        last_value = 0.0
        if truncated and not terminated and self.buffer.rewards:
            final_tensor = torch.as_tensor(
                observation, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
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
            "episode_reward": float(sum(self.buffer.rewards)),
            "steps": len(self.buffer.rewards),
            "kl": self.measured_kl,
            "model_steps": 0,
            "search_steps": 0,
            "loss": self.last_loss,
            "catch_success": bool(info.get("catch_success", False)),
            "fuel_used": float(info.get("fuel_used", 0.0)),
            "position_error": float(info.get("position_error", 0.0)),
            "relative_velocity": float(info.get("relative_velocity", 0.0)),
        }

    def _flat_parameters(self) -> torch.Tensor:
        return torch.cat([parameter.detach().reshape(-1) for parameter in self.policy.parameters()])

    def _set_flat_parameters(self, flat: torch.Tensor) -> None:
        offset = 0
        for parameter in self.policy.parameters():
            size = parameter.numel()
            parameter.data.copy_(flat[offset : offset + size].reshape_as(parameter))
            offset += size

    def _fisher_vector_product(
        self,
        vector: torch.Tensor,
        observations: torch.Tensor,
        actions: torch.Tensor,
        old_log_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        """Hessian of mean KL (the Fisher information) times a vector."""
        parameters = [parameter for parameter in self.policy.parameters()]
        log_probabilities = self.policy.log_prob(observations, actions)
        kl = (old_log_probabilities - log_probabilities).mean()
        kl_gradient = torch.autograd.grad(kl, parameters, create_graph=True, retain_graph=True)
        flat_gradient = torch.cat([gradient.reshape(-1) for gradient in kl_gradient])
        products = torch.autograd.grad(
            torch.dot(flat_gradient, vector), parameters, retain_graph=False
        )
        flat_product = torch.cat([product.reshape(-1) for product in products])
        return flat_product + float(self.config["damping"]) * vector

    def _conjugate_gradient(
        self,
        gradient: torch.Tensor,
        observations: torch.Tensor,
        actions: torch.Tensor,
        old_log_probabilities: torch.Tensor,
    ) -> torch.Tensor:
        """Solve F x = g with the linear conjugate gradient method."""
        direction = torch.zeros_like(gradient)
        residual = gradient.clone()
        preconditioned = residual.clone()
        for _ in range(int(self.config["cg_iterations"])):
            fisher_preconditioned = self._fisher_vector_product(
                preconditioned, observations, actions, old_log_probabilities
            )
            denominator = torch.dot(preconditioned, fisher_preconditioned)
            if abs(float(denominator)) < 1e-12:
                break
            alpha = torch.dot(residual, preconditioned) / denominator
            direction = direction + alpha * preconditioned
            residual = residual - alpha * fisher_preconditioned
            preconditioned = residual.clone()
        return direction

    def update(self) -> float:
        """Enforce the KL trust region with backtracking line search."""
        data = self.buffer.tensors()
        observations = data["observations"].to(self.device)
        actions = data["actions"].to(self.device)
        advantages = data["advantages"].to(self.device)
        returns = data["returns"].to(self.device)
        old_log_probabilities = data["log_probabilities"].to(self.device)

        log_probabilities = self.policy.log_prob(observations, actions)
        ratio = torch.exp(log_probabilities - old_log_probabilities)
        surrogate = (ratio * advantages).mean()
        parameters = [parameter for parameter in self.policy.parameters()]
        gradient = torch.autograd.grad(surrogate, parameters, retain_graph=True)
        flat_gradient = torch.cat([grad.reshape(-1) for grad in gradient])
        step_direction = self._conjugate_gradient(
            flat_gradient, observations, actions, old_log_probabilities
        )

        curvature = torch.dot(
            step_direction,
            self._fisher_vector_product(
                step_direction, observations, actions, old_log_probabilities
            ),
        )
        if float(curvature) <= 1e-12:
            return 0.0
        scale = torch.sqrt(torch.tensor(float(self.config["max_kl"]), device=self.device) / curvature)
        full_step = scale * step_direction
        old_parameters = self._flat_parameters()

        accepted = False
        coefficient = 1.0
        for _ in range(int(self.config["line_search_steps"])):
            candidate = old_parameters + coefficient * full_step
            self._set_flat_parameters(candidate)
            with torch.no_grad():
                new_log_probabilities = self.policy.log_prob(observations, actions)
                delta = old_log_probabilities - new_log_probabilities
                kl = float((torch.exp(delta) - 1.0 - delta).mean())
                new_surrogate = (
                    torch.exp(new_log_probabilities - old_log_probabilities) * advantages
                ).mean()
            if kl <= float(self.config["max_kl"]) and new_surrogate >= surrogate.detach():
                accepted = True
                self.measured_kl = kl
                self.last_loss = float(-new_surrogate.item())
                break
            coefficient *= 0.5
        if not accepted:
            self._set_flat_parameters(old_parameters)
            self.measured_kl = 0.0

        for _ in range(int(self.config["value_epochs"])):
            values = self.value_network(observations).squeeze(-1)
            value_loss = torch.nn.functional.mse_loss(values, returns)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            self.value_optimizer.step()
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
        return {"value_optimizer": self.value_optimizer.state_dict()}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer checkpoint state."""
        if "value_optimizer" in state:
            self.value_optimizer.load_state_dict(state["value_optimizer"])

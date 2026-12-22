"""Squashed Gaussian policy shared by the continuous-control algorithms."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, TanhTransform, TransformedDistribution

from chopstick_rl.networks.mlp import MLP

ACTION_DIM = 8
_LOG_STD_MIN = -5.0
_LOG_STD_MAX = 2.0
_TANH_EPS = 1e-6


def scale_action(raw: torch.Tensor) -> torch.Tensor:
    """Map raw [-1, 1] outputs to the environment's action ranges."""
    scaled = raw.clone()
    scaled[..., 0] = (raw[..., 0] + 1.0) / 2.0
    return scaled


def unscale_action(action: torch.Tensor) -> torch.Tensor:
    """Map environment actions back to raw [-1, 1]."""
    raw = action.clone()
    raw[..., 0] = 2.0 * action[..., 0] - 1.0
    return raw


class SquashedGaussianPolicy(nn.Module):
    """Gaussian policy in raw action space, squashed by tanh, then scaled."""

    def __init__(
        self,
        observation_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        log_std_init: float | Sequence[float] = -0.5,
        action_scale: float | Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.mean_net = MLP(observation_dim, ACTION_DIM, hidden_sizes)
        if isinstance(log_std_init, Sequence) and not isinstance(log_std_init, (str, bytes)):
            values = [float(value) for value in log_std_init]
            if len(values) != ACTION_DIM:
                raise ValueError(
                    f"log_std_init must have {ACTION_DIM} values, got {len(values)}"
                )
            initial = torch.tensor(values, dtype=torch.float32)
        else:
            initial = torch.full((ACTION_DIM,), float(log_std_init))
        self.log_std = nn.Parameter(initial)
        if action_scale is None:
            scale_values = [1.0] * ACTION_DIM
        elif isinstance(action_scale, Sequence) and not isinstance(action_scale, (str, bytes)):
            scale_values = [float(value) for value in action_scale]
            if len(scale_values) != ACTION_DIM:
                raise ValueError(
                    f"action_scale must have {ACTION_DIM} values, got {len(scale_values)}"
                )
        else:
            scale_values = [float(action_scale)] * ACTION_DIM
        if any(value <= 0.0 for value in scale_values):
            raise ValueError("action_scale values must be positive")
        self.register_buffer(
            "action_scale", torch.tensor(scale_values, dtype=torch.float32), persistent=False
        )

    def _scale_output(self, raw: torch.Tensor) -> torch.Tensor:
        """Map squashed raw actions to environment actions with per-dim gains."""
        scaled = scale_action(raw)
        scaled[..., 1:] = scaled[..., 1:] * self.action_scale[1:]
        return scaled

    def _unscale_output(self, action: torch.Tensor) -> torch.Tensor:
        """Invert per-dim gains and throttle compression to raw [-1, 1]."""
        unscaled = action.clone()
        unscaled[..., 1:] = unscaled[..., 1:] / self.action_scale[1:]
        return unscale_action(unscaled)

    def _log_scale(self) -> torch.Tensor:
        """Log Jacobian determinant of the action output transform."""
        return math.log(0.5) + torch.log(self.action_scale[1:]).sum()

    def _std(self, mean: torch.Tensor) -> torch.Tensor:
        return self.log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX).exp().expand_as(mean)

    def _base_distribution(self, observation: torch.Tensor) -> Normal:
        mean = self.mean_net(observation)
        return Normal(mean, self._std(mean))

    def distribution(self, observation: torch.Tensor) -> TransformedDistribution:
        """Return the raw-action distribution for a batch of observations."""
        return TransformedDistribution(
            self._base_distribution(observation), [TanhTransform(cache_size=1)]
        )

    @staticmethod
    def _tanh_log_det(u: torch.Tensor) -> torch.Tensor:
        """Stable log|d tanh(u)/du| = log(sech^2(u))."""
        magnitude = u.abs()
        return 2.0 * (math.log(2.0) - magnitude - F.softplus(-2.0 * magnitude))

    def _diag_log_prob(
        self, observation: torch.Tensor, u: torch.Tensor, mean: torch.Tensor
    ) -> torch.Tensor:
        log_std = self.log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX)
        std = log_std.exp()
        standardized = (u - mean) / std
        return (
            -0.5 * standardized.pow(2)
            - log_std
            - 0.5 * math.log(2.0 * math.pi)
        ).sum(dim=-1) - self._tanh_log_det(u).sum(dim=-1) - self._log_scale()

    def sample(
        self, observation: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (environment action, log probability of that action)."""
        mean = self.mean_net(observation)
        if deterministic:
            raw = torch.tanh(mean)
            log_prob = torch.zeros(observation.shape[0], device=observation.device)
        else:
            log_std = self.log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX)
            u = mean + log_std.exp() * torch.randn_like(mean)
            raw = torch.tanh(u)
            log_prob = self._diag_log_prob(observation, u, mean)
        return self._scale_output(raw), log_prob

    def log_prob(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Log probability of an environment action under this policy."""
        # Clamp away from exact +/-1 so atanh and log(1 - y^2) stay finite when
        # a learned mean saturates the tanh.
        raw = self._unscale_output(action).clamp(-1.0 + _TANH_EPS, 1.0 - _TANH_EPS)
        mean = self.mean_net(observation)
        u = torch.atanh(raw)
        return self._diag_log_prob(observation, u, mean)

    def entropy(self, observation: torch.Tensor) -> torch.Tensor:
        """Approximate entropy via sampled raw actions."""
        mean = self.mean_net(observation)
        log_std = self.log_std.clamp(_LOG_STD_MIN, _LOG_STD_MAX)
        u = mean + log_std.exp() * torch.randn_like(mean)
        log_prob = self._diag_log_prob(observation, u, mean)
        return -log_prob.mean()

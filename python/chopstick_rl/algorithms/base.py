"""Common agent interface used by the training CLI."""

from __future__ import annotations

import abc
import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_checkpoint_file(path: str | Path, device: torch.device | str) -> dict[str, Any]:
    """Deserialize an untrusted checkpoint without running code stored in it.

    ``weights_only=True`` limits unpickling to tensors and plain Python values.
    Every checkpoint read in this package must go through this function.
    """
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except OSError:
        raise
    except Exception as error:
        raise ValueError(
            f"cannot load checkpoint {path}: the file is malformed, or holds objects "
            "other than tensors and plain Python values. See 'Checkpoint trust "
            "boundary' in docs/EXPERIMENTS.md."
        ) from error
    if not isinstance(payload, dict):
        raise TypeError(
            f"cannot load checkpoint {path}: expected a mapping, got {type(payload).__name__}"
        )
    return payload


class BaseAgent(abc.ABC):
    """Every algorithm exposes the same three operations to the trainer.

    Agents can be constructed with an observation dimension (used by the
    training CLI) or directly with a CHOPSTICK environment
    (``PPOAgent(env)``).  The latter enables the small beginner-facing
    ``train()``, ``evaluate()`` and ``render()`` helpers.
    """

    name = "base"
    action_space_type = "unspecified"

    def __init__(
        self,
        observation_dim: int | Any,
        config: dict[str, Any] | None = None,
        device: str = "cpu",
    ) -> None:
        self.env: Any | None = None
        if isinstance(observation_dim, (int, np.integer)):
            self.observation_dim = int(observation_dim)
        else:
            self.env = observation_dim
            shape = getattr(getattr(observation_dim, "observation_space", None), "shape", None)
            if not shape:
                raise TypeError(
                    "observation_dim must be an int or an environment with "
                    "an observation_space.shape"
                )
            self.observation_dim = int(np.prod(shape))
        self.config = config or {}
        self.device = torch.device(device)
        self.total_steps = 0
        self.episodes = 0
        self.model_steps = 0
        self.search_steps = 0
        self.last_training_stats: list[dict[str, Any]] = []

    def _resolve_env(self, env: Any | None) -> Any:
        selected = env if env is not None else self.env
        if selected is None:
            raise ValueError("pass an environment or construct the agent with one")
        self.env = selected
        return selected

    def train(
        self,
        env: Any | None = None,
        *,
        episodes: int = 100,
        seed: int = 0,
        explore: bool = True,
    ) -> list[dict[str, Any]]:
        """Run a beginner-friendly training loop and return per-episode stats.

        This is a thin helper over :meth:`run_episode`; it uses the same
        algorithm-specific update path as the CLI.
        """
        selected = self._resolve_env(env)
        stats: list[dict[str, Any]] = []
        for episode in range(int(episodes)):
            stats.append(
                self.run_episode(selected, seed=seed + episode, explore=explore)
            )
        self.last_training_stats = stats
        return stats

    def evaluate(
        self,
        env: Any | None = None,
        *,
        episodes: int = 10,
        seed: int = 0,
        max_steps: int | None = None,
        deterministic: bool = True,
    ) -> dict[str, Any]:
        """Run evaluation episodes without updating the agent."""
        selected = self._resolve_env(env)
        limit = int(max_steps or self.config.get("max_steps", 2000))
        rows: list[dict[str, Any]] = []
        for episode in range(int(episodes)):
            model_start = self.model_steps
            search_start = self.search_steps
            observation, info = selected.reset(seed=seed + episode)
            episode_reward = 0.0
            steps = 0
            for _ in range(limit):
                observation, reward, terminated, truncated, info = selected.step(
                    self.act(observation, deterministic=deterministic)
                )
                episode_reward += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            rows.append(
                {
                    "seed": seed + episode,
                    "episode_reward": episode_reward,
                    "steps": steps,
                    "model_steps": self.model_steps - model_start,
                    "search_steps": self.search_steps - search_start,
                    "catch_success": bool(info.get("catch_success", False)),
                    "fuel_used": float(info.get("fuel_used", 0.0)),
                    "position_error": float(info.get("position_error", 0.0)),
                    "relative_velocity": float(info.get("relative_velocity", 0.0)),
                    "termination_reason": str(info.get("termination_reason", "")),
                }
            )
        return {
            "algorithm": self.name,
            "episodes": len(rows),
            "mean_reward": float(np.mean([row["episode_reward"] for row in rows])),
            "success_rate": float(np.mean([row["catch_success"] for row in rows])),
            "mean_steps": float(np.mean([row["steps"] for row in rows])),
            "mean_fuel_used": float(np.mean([row["fuel_used"] for row in rows])),
            "mean_position_error": float(
                np.mean([row["position_error"] for row in rows])
            ),
            "mean_relative_velocity": float(
                np.mean([row["relative_velocity"] for row in rows])
            ),
            "episodes_detail": rows,
        }

    def render(self) -> None:
        """Render the environment the agent was constructed or trained with."""
        selected = self._resolve_env(None)
        selected.render()

    @abc.abstractmethod
    def act(self, observation: np.ndarray, deterministic: bool = False) -> Any:
        """Select an action for one observation."""

    @abc.abstractmethod
    def run_episode(self, env: Any, seed: int | None = None, explore: bool = True) -> dict[str, Any]:
        """Collect one episode (or group) and perform all algorithm updates."""

    @abc.abstractmethod
    def networks_state(self) -> dict[str, Any]:
        """Return serializable network state."""

    @abc.abstractmethod
    def load_networks_state(self, state: dict[str, Any]) -> None:
        """Restore network state."""

    def save(self, path: str | Path) -> None:
        """Write a checkpoint."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm": self.name,
                "networks": self.networks_state(),
                "total_steps": self.total_steps,
                "episodes": self.episodes,
            },
            destination,
        )

    def load(self, path: str | Path) -> None:
        """Read a checkpoint and reject a mismatched or malformed one.

        The agent is left unchanged when the checkpoint is rejected.
        """
        checkpoint = load_checkpoint_file(path, self.device)
        algorithm = checkpoint.get("algorithm")
        if algorithm is not None and algorithm != self.name:
            raise ValueError(
                f"checkpoint is for {algorithm!r}, but this agent is {self.name!r}"
            )
        networks = checkpoint.get("networks")
        if not isinstance(networks, dict):
            raise TypeError(f"checkpoint {path} has no 'networks' mapping")
        try:
            total_steps = int(checkpoint.get("total_steps", 0))
            episodes = int(checkpoint.get("episodes", 0))
        except (TypeError, ValueError, RuntimeError, OverflowError) as error:
            raise ValueError(f"checkpoint {path} has an invalid step or episode count") from error

        # A later network can fail after an earlier one was already loaded.
        previous = copy.deepcopy(self.networks_state())
        try:
            self.load_networks_state(networks)
        except Exception as error:
            self.load_networks_state(previous)
            raise ValueError(
                f"checkpoint {path} does not match this {self.name!r} agent: {error}"
            ) from error
        self.total_steps = total_steps
        self.episodes = episodes

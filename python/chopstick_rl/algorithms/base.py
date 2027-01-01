"""Common agent interface used by the training CLI."""

from __future__ import annotations

import abc
import hashlib
import json
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chopstick_rl.environment.unity_bridge import ACTION_SIZE

CHECKPOINT_FORMAT_VERSION = 1


def _library_version() -> str:
    """Return the installed chopstick-rl package version, if available."""
    try:
        return version("chopstick-rl")
    except PackageNotFoundError:
        return "unknown"


def _json_safe(value: Any) -> Any:
    """Convert config values into JSON-serializable primitives."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch RNG states."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].to(dtype=torch.uint8, device="cpu"))
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(
            [tensor.to(dtype=torch.uint8, device="cpu") for tensor in state["torch_cuda"]]
        )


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
        action_space = getattr(self.env, "action_space", None)
        if hasattr(action_space, "n"):
            self.action_size = int(action_space.n)
        elif getattr(action_space, "shape", None):
            self.action_size = int(np.prod(action_space.shape))
        else:
            self.action_size = ACTION_SIZE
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

    def optimizers_state(self) -> dict[str, Any]:
        """Return serializable optimizer state."""
        return {}

    def load_optimizers_state(self, state: dict[str, Any]) -> None:
        """Restore optimizer state."""

    def schedulers_state(self) -> dict[str, Any]:
        """Return serializable learning-rate scheduler state."""
        return {}

    def load_schedulers_state(self, state: dict[str, Any]) -> None:
        """Restore learning-rate scheduler state."""

    def config_hash(self) -> str:
        """Return a stable SHA-256 hash of the resolved algorithm config."""
        canonical = json.dumps(
            _json_safe(self.config),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        """Write a versioned checkpoint with weights, optimizer, RNG and counters."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "library_version": _library_version(),
                "algorithm": self.name,
                "observation_size": int(self.observation_dim),
                "action_size": int(self.action_size),
                "config_hash": self.config_hash(),
                "networks": self.networks_state(),
                "optimizers": self.optimizers_state(),
                "schedulers": self.schedulers_state(),
                "rng_state": _capture_rng_state(),
                "total_steps": int(self.total_steps),
                "episodes": int(self.episodes),
                "model_steps": int(self.model_steps),
                "search_steps": int(self.search_steps),
            },
            destination,
        )

    def load(self, path: str | Path) -> None:
        """Read a checkpoint and reject incompatible schema, sizes, or config."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError("checkpoint payload must be a mapping")

        version_value = checkpoint.get("format_version")
        if version_value != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"unsupported checkpoint format_version {version_value!r}; "
                f"expected {CHECKPOINT_FORMAT_VERSION}"
            )

        algorithm = checkpoint.get("algorithm")
        if algorithm != self.name:
            raise ValueError(
                f"checkpoint is for {algorithm!r}, but this agent is {self.name!r}"
            )

        observation_size = checkpoint.get("observation_size")
        if observation_size != self.observation_dim:
            raise ValueError(
                f"checkpoint observation_size {observation_size!r} does not match "
                f"agent observation_dim {self.observation_dim!r}"
            )

        action_size = checkpoint.get("action_size")
        if action_size != self.action_size:
            raise ValueError(
                f"checkpoint action_size {action_size!r} does not match "
                f"agent action_size {self.action_size!r}"
            )

        expected_hash = self.config_hash()
        ckpt_hash = checkpoint.get("config_hash")
        if ckpt_hash != expected_hash:
            raise ValueError(
                f"checkpoint config_hash {ckpt_hash!r} does not match "
                f"agent config_hash {expected_hash!r}"
            )

        self.load_networks_state(checkpoint["networks"])
        self.load_optimizers_state(checkpoint.get("optimizers", {}))
        self.load_schedulers_state(checkpoint.get("schedulers", {}))
        if "rng_state" in checkpoint and isinstance(checkpoint["rng_state"], dict):
            _restore_rng_state(checkpoint["rng_state"])

        self.total_steps = int(checkpoint.get("total_steps", 0))
        self.episodes = int(checkpoint.get("episodes", 0))
        self.model_steps = int(checkpoint.get("model_steps", 0))
        self.search_steps = int(checkpoint.get("search_steps", 0))

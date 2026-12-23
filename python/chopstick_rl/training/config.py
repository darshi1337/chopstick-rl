"""Load and validate CHOPSTICK YAML configuration files."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"

_SECTION_KEYS: dict[str, set[str]] = {
    "experiment": {
        "name",
        "seed",
        "deterministic_seeds",
        "episodes",
        "max_episode_steps",
        "checkpoint_every_episodes",
        "checkpoint_every_steps",
        "log_every_steps",
    },
    "environment": {
        "use_unity",
        "unity_host",
        "unity_port",
        "time_scale",
        "control_mode",
        "observation_mode",
    },
    "physics": {
        "fixed_delta_time",
        "gravity",
        "initial_altitude",
        "target_height",
        "target_x",
        "max_thrust_to_weight",
        "dry_mass",
        "propellant_mass",
        "wind_speed_max",
    },
    "logging": {"backend", "output_dir", "save_csv"},
    "algorithm": set(),
}

_ALGORITHM_KEYS = {
    "learning_rate",
    "gamma",
    "epsilon_start",
    "epsilon_end",
    "epsilon_decay",
    "target_sync_steps",
    "buffer_size",
    "batch_size",
    "hidden_sizes",
    "max_steps",
    "discrete_actions",
    "entropy_coefficient",
    "use_baseline",
    "normalize_returns",
    "group_size",
    "clip_epsilon",
    "kl_coefficient",
    "epochs",
    "gae_lambda",
    "max_kl",
    "damping",
    "cg_iterations",
    "line_search_steps",
    "value_epochs",
    "value_coefficient",
    "minibatch_size",
    "log_std_init",
    "action_scale",
    "zero_init_policy",
    "max_grad_norm",
    "observation_scale",
    "init_checkpoint",
    "bc_coefficient",
    "reward_scale",
    "ensemble_size",
    "horizon",
    "cem_samples",
    "cem_elites",
    "cem_iterations",
    "cem_initial_std",
    "model_warmup_steps",
    "model_train_interval",
    "model_epochs",
    "model_batch_size",
    "mcts_simulations",
    "mcts_depth",
    "max_children",
    "cpuct",
    "temperature",
    "dirichlet_alpha",
    "dirichlet_fraction",
    "train_epochs",
    "model_train_epochs",
}
_SECTION_KEYS["algorithm"] = _ALGORITHM_KEYS

_VALUE_TYPES: dict[str, dict[str, str]] = {
    "experiment": {
        "name": "string",
        "seed": "integer",
        "deterministic_seeds": "boolean",
        "episodes": "integer",
        "max_episode_steps": "integer",
        "checkpoint_every_episodes": "integer",
        "checkpoint_every_steps": "integer",
        "log_every_steps": "integer",
    },
    "environment": {
        "use_unity": "boolean",
        "unity_host": "string",
        "unity_port": "integer",
        "time_scale": "number",
        "control_mode": "string",
        "observation_mode": "string",
    },
    "physics": {
        "fixed_delta_time": "number",
        "gravity": "number",
        "initial_altitude": "number",
        "target_height": "number",
        "target_x": "number",
        "max_thrust_to_weight": "number",
        "dry_mass": "number",
        "propellant_mass": "number",
        "wind_speed_max": "number",
    },
    "logging": {
        "backend": "string",
        "output_dir": "string",
        "save_csv": "boolean",
    },
}

_ALGORITHM_NUMBER_KEYS = {
    "learning_rate",
    "gamma",
    "epsilon_start",
    "epsilon_end",
    "epsilon_decay",
    "entropy_coefficient",
    "clip_epsilon",
    "kl_coefficient",
    "gae_lambda",
    "max_kl",
    "damping",
    "value_coefficient",
    "max_grad_norm",
    "bc_coefficient",
    "reward_scale",
    "cem_initial_std",
    "cpuct",
    "temperature",
    "dirichlet_alpha",
    "dirichlet_fraction",
}
_ALGORITHM_INTEGER_KEYS = {
    "target_sync_steps",
    "buffer_size",
    "batch_size",
    "max_steps",
    "discrete_actions",
    "group_size",
    "epochs",
    "cg_iterations",
    "line_search_steps",
    "value_epochs",
    "minibatch_size",
    "ensemble_size",
    "horizon",
    "cem_samples",
    "cem_elites",
    "cem_iterations",
    "model_warmup_steps",
    "model_train_interval",
    "model_epochs",
    "model_batch_size",
    "mcts_simulations",
    "mcts_depth",
    "max_children",
    "train_epochs",
    "model_train_epochs",
}
_ALGORITHM_BOOL_KEYS = {"use_baseline", "normalize_returns", "zero_init_policy"}
_ALGORITHM_LIST_KEYS = {"hidden_sizes", "action_scale", "observation_scale"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_type(path: str, value: Any, expected: str) -> None:
    valid = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "number": _is_number(value),
    }[expected]
    if not valid:
        raise ValueError(f"{path}: expected {expected}, got {type(value).__name__}")


def _check_algorithm_value(path: str, key: str, value: Any) -> None:
    if key in _ALGORITHM_NUMBER_KEYS:
        _check_type(path, value, "number")
    elif key in _ALGORITHM_INTEGER_KEYS:
        _check_type(path, value, "integer")
    elif key in _ALGORITHM_BOOL_KEYS:
        _check_type(path, value, "boolean")
    elif key in _ALGORITHM_LIST_KEYS:
        if key in {"action_scale", "observation_scale"} and value is None:
            return
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected a list of numbers")
        if key == "hidden_sizes":
            if not value or any(
                not isinstance(item, int) or isinstance(item, bool) or item <= 0
                for item in value
            ):
                raise ValueError(f"{path}: expected positive integers")
        elif any(not _is_number(item) for item in value):
            raise ValueError(f"{path}: expected a list of numbers")
    elif key == "log_std_init":
        if _is_number(value):
            return
        if not isinstance(value, (list, tuple)) or any(
            not _is_number(item) for item in value
        ):
            raise ValueError(f"{path}: expected a number or a list of numbers")
    elif key == "init_checkpoint" and value is not None and not isinstance(value, str):
        raise ValueError(f"{path}: expected a string or null")


def _check_range(section: str, path: str, key: str, value: Any) -> None:
    if section == "experiment" and key in {
        "episodes",
        "max_episode_steps",
        "checkpoint_every_episodes",
    } and value <= 0:
        raise ValueError(f"{path}: expected a positive integer")
    if section == "environment":
        if key == "unity_port" and not 1 <= value <= 65535:
            raise ValueError(f"{path}: expected a port in 1..65535")
        if key == "time_scale" and value <= 0:
            raise ValueError(f"{path}: expected a positive number")
        if key == "control_mode" and value not in {"continuous", "discrete"}:
            raise ValueError(f"{path}: expected 'continuous' or 'discrete'")
        if key == "observation_mode" and value != "numerical":
            raise ValueError(f"{path}: expected 'numerical'")
    if section == "algorithm":
        if key in {
            "max_steps",
            "minibatch_size",
            "epochs",
            "batch_size",
            "group_size",
            "horizon",
            "cem_samples",
            "cem_elites",
            "cem_iterations",
            "model_epochs",
            "model_batch_size",
            "mcts_simulations",
            "mcts_depth",
            "max_children",
            "train_epochs",
            "model_train_epochs",
        } and value <= 0:
            raise ValueError(f"{path}: expected a positive integer")
        if key in {"learning_rate", "bc_coefficient", "reward_scale"} and value < 0:
            raise ValueError(f"{path}: expected a non-negative number")
        if key in {"gamma", "gae_lambda"} and not 0 <= value <= 1:
            raise ValueError(f"{path}: expected a value in [0, 1]")
        if key == "clip_epsilon" and value < 0:
            raise ValueError(f"{path}: expected a non-negative number")


def _validate_config(config: Any, source: str) -> None:
    if not isinstance(config, dict):
        raise TypeError(f"{source}: top-level config must be a mapping")
    for section, values in config.items():
        if section not in _SECTION_KEYS:
            raise ValueError(f"{source}: unknown config section {section!r}")
        if not isinstance(values, dict):
            raise TypeError(f"{source}: {section} must be a mapping")
        for key, value in values.items():
            path = f"{section}.{key}"
            if key not in _SECTION_KEYS[section]:
                raise ValueError(f"{source}: unknown config key {path}")
            if section == "algorithm":
                _check_algorithm_value(path, key, value)
            else:
                _check_type(path, value, _VALUE_TYPES[section][key])
            _check_range(section, path, key, value)


def resolve_config_path(path: str | Path) -> Path:
    """Resolve a config from disk or from the installed package."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        for packaged in (CONFIG_DIR / candidate, CONFIG_DIR / candidate.name):
            if packaged.is_file():
                return packaged
    return candidate


def load_config(path: str | Path) -> dict[str, Any]:
    """Layer a validated algorithm config over the shared base config."""
    base_path = CONFIG_DIR / "base.yaml"
    base = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    config_path = resolve_config_path(path)
    override = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    _validate_config(base, str(base_path))
    _validate_config(override, str(config_path))
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    _validate_config(merged, str(config_path))
    return merged

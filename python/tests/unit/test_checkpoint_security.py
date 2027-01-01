"""Checkpoints are untrusted input: loading one must never run code from it."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from chopstick_rl.algorithms.dqn import DQNAgent
from chopstick_rl.algorithms.pets import PETSAgent
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from test_algorithms import AGENTS

SMALL: dict[str, Any] = {"max_steps": 6, "hidden_sizes": (8, 8)}


class _Payload:
    """Creates a marker file if it is ever unpickled."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def _assert_same(left: Any, right: Any) -> None:
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_same(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_same(first, second)
    elif isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize(("agent_class", "config", "mode"), AGENTS)
def test_trained_checkpoint_round_trips(agent_class, config, mode, tmp_path: Path) -> None:
    """Networks and counters of every algorithm survive the restricted loader."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": mode}},
        use_unity=False,
        bridge=MockUnityBridge(max_steps=6),
    )
    torch.manual_seed(1)
    agent = agent_class(observation_dim=36, config=config)
    agent.run_episode(env, seed=7)
    env.close()
    path = tmp_path / "latest.pt"
    agent.save(path)

    torch.manual_seed(2)
    restored = agent_class(observation_dim=36, config=config)
    restored.load(path)

    _assert_same(agent.networks_state(), restored.networks_state())
    assert (restored.total_steps, restored.episodes) == (agent.total_steps, agent.episodes)


@pytest.mark.parametrize("zipped", [True, False])
@pytest.mark.parametrize("nested", [True, False])
def test_malicious_checkpoint_is_rejected(tmp_path: Path, zipped: bool, nested: bool) -> None:
    """Neither the zip nor the legacy pickle format can run code."""
    marker = tmp_path / "executed"
    payload: Any = _Payload(marker)
    if nested:
        payload = {"algorithm": "ppo", "networks": {"policy": payload}}
    path = tmp_path / "evil.pt"
    if zipped:
        torch.save(payload, path)
    else:
        path.write_bytes(pickle.dumps(payload, protocol=2))

    agent = PPOAgent(36, SMALL)
    before = {key: value.clone() for key, value in agent.policy.state_dict().items()}
    with pytest.raises(ValueError, match="cannot load checkpoint"):
        agent.load(path)
    with pytest.raises(ValueError, match="cannot load checkpoint"):
        PPOAgent(36, {**SMALL, "init_checkpoint": str(path)})

    assert not marker.exists()
    _assert_same(before, agent.policy.state_dict())


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"not a checkpoint", "cannot load checkpoint"),
        (b"", "cannot load checkpoint"),
        ([1, 2, 3], "expected a mapping"),
        ({"algorithm": "ppo"}, "no 'networks' mapping"),
        ({"algorithm": "ppo", "networks": {}, "episodes": "many"}, "invalid step or episode"),
        ({"algorithm": "ppo", "networks": {"scale": np.float32(1.0)}}, "cannot load checkpoint"),
    ],
)
def test_unsupported_checkpoint_is_rejected(tmp_path: Path, content: Any, message: str) -> None:
    path = tmp_path / "bad.pt"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        torch.save(content, path)
    with pytest.raises((TypeError, ValueError), match=message):
        PPOAgent(36, SMALL).load(path)


def test_missing_checkpoint_stays_a_file_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        PPOAgent(36, SMALL).load(tmp_path / "absent.pt")


def test_partially_matching_checkpoint_changes_nothing(tmp_path: Path) -> None:
    """A valid policy followed by a wrong value network must not be half applied."""
    source = PPOAgent(36, SMALL)
    path = tmp_path / "mixed.pt"
    torch.save(
        {
            "algorithm": "ppo",
            "networks": {"policy": source.policy.state_dict(), "value_network": {}},
            "total_steps": 99,
        },
        path,
    )
    torch.manual_seed(3)
    agent = PPOAgent(36, SMALL)
    before = {key: value.clone() for key, value in agent.policy.state_dict().items()}
    with pytest.raises(ValueError, match="does not match"):
        agent.load(path)
    _assert_same(before, agent.policy.state_dict())
    assert agent.total_steps == 0


def test_short_ensemble_and_wrong_shape_are_rejected(tmp_path: Path) -> None:
    pets_path = tmp_path / "pets.pt"
    PETSAgent(36, {**SMALL, "ensemble_size": 1}).save(pets_path)
    with pytest.raises(ValueError, match="does not match"):
        PETSAgent(36, {**SMALL, "ensemble_size": 2}).load(pets_path)

    dqn_path = tmp_path / "dqn.pt"
    DQNAgent(36, SMALL).save(dqn_path)
    with pytest.raises(ValueError, match="does not match"):
        DQNAgent(36, {**SMALL, "hidden_sizes": (16, 16)}).load(dqn_path)


def test_shipped_warm_start_loads_with_restricted_loader() -> None:
    root = Path(__file__).resolve().parents[2]
    state = torch.load(
        root / "chopstick_rl" / "checkpoints" / "ppo_bc_warmstart.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert {"policy", "value", "action_scale"} <= state.keys()

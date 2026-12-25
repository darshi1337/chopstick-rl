"""Smoke tests proving every algorithm can collect, update and checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
import torch
from chopstick_rl.algorithms.alphazero import AlphaZeroAgent
from chopstick_rl.algorithms.dqn import DQNAgent
from chopstick_rl.algorithms.grpo import GRPOAgent
from chopstick_rl.algorithms.pets import PETSAgent
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.algorithms.reinforce import REINFORCEAgent
from chopstick_rl.algorithms.trpo import TRPOAgent
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.training.train import (
    load_config,
    make_agent,
    validate_agent_environment,
)

ROOT = Path(__file__).resolve().parents[3]

SHORT: dict[str, Any] = {"max_steps": 6, "hidden_sizes": (16, 16)}

AGENTS: list[tuple[type, dict[str, Any], str]] = [
    (DQNAgent, {**SHORT, "buffer_size": 32, "batch_size": 4}, "discrete"),
    (REINFORCEAgent, {**SHORT, "normalize_returns": False}, "continuous"),
    (GRPOAgent, {**SHORT, "group_size": 2, "epochs": 1}, "continuous"),
    (
        TRPOAgent,
        {**SHORT, "cg_iterations": 3, "line_search_steps": 2, "value_epochs": 1},
        "continuous",
    ),
    (PPOAgent, {**SHORT, "epochs": 1, "minibatch_size": 4}, "continuous"),
    (
        PETSAgent,
        {
            **SHORT,
            "ensemble_size": 2,
            "horizon": 2,
            "cem_samples": 4,
            "cem_elites": 2,
            "cem_iterations": 1,
            "model_warmup_steps": 2,
            "model_train_interval": 2,
            "model_epochs": 1,
            "model_batch_size": 4,
        },
        "continuous",
    ),
    (
        AlphaZeroAgent,
        {
            **SHORT,
            "mcts_simulations": 2,
            "mcts_depth": 2,
            "model_warmup_steps": 1,
            "train_epochs": 1,
            "model_train_epochs": 1,
        },
        "discrete",
    ),
]


@pytest.mark.parametrize(("agent_class", "config", "mode"), AGENTS)
def test_agent_runs_one_episode(agent_class, config, mode, tmp_path) -> None:
    """Each learner completes an episode and returns finite statistics."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": mode}},
        use_unity=False,
        bridge=MockUnityBridge(max_steps=6),
    )
    agent = agent_class(observation_dim=36, config=config)
    stats = agent.run_episode(env, seed=7)
    assert np.isfinite(stats["episode_reward"])
    assert stats["steps"] > 0
    assert isinstance(stats["catch_success"], bool)
    assert np.isfinite(stats.get("loss", 0.0))

    checkpoint = tmp_path / f"{agent.name}.pt"
    agent.save(checkpoint)
    agent.load(checkpoint)
    assert agent.total_steps == stats["steps"]
    env.close()


def test_agent_names_are_distinct() -> None:
    """The seven implementations remain separate modules."""
    names = [agent_class(observation_dim=36, config=config).name for agent_class, config, _ in AGENTS]
    assert len(set(names)) == 7


def test_discrete_configs_and_trainer_validation() -> None:
    """DQN/AlphaZero configs select discrete mode and mismatches fail loudly."""
    for name in ("dqn", "alphazero"):
        config = load_config(ROOT / "python" / "configs" / f"{name}.yaml")
        assert config["environment"]["control_mode"] == "discrete"

    env = ChopstickEnv(
        config={"environment": {"control_mode": "continuous"}},
        use_unity=False,
        bridge=MockUnityBridge(max_steps=1),
    )
    dqn = make_agent("dqn", 36, {"algorithm": {"hidden_sizes": (8, 8)}}, "cpu")
    try:
        with pytest.raises(ValueError, match="control_mode"):
            validate_agent_environment("dqn", dqn, env)
    finally:
        env.close()


def test_checkpoint_rejects_a_different_algorithm(tmp_path: Path) -> None:
    """Loading another learner's checkpoint is an explicit error."""
    dqn = DQNAgent(36, {**SHORT, "hidden_sizes": (8, 8)})
    ppo = PPOAgent(36, {**SHORT, "hidden_sizes": (8, 8)})
    path = tmp_path / "dqn.pt"
    dqn.save(path)
    with pytest.raises(ValueError, match="checkpoint"):
        ppo.load(path)


def test_mock_timeout_and_terminal_flags_are_mutually_exclusive() -> None:
    """A terminal event wins when it happens on the configured last step."""
    timeout_bridge = MockUnityBridge(max_steps=1)
    timeout_bridge.reset(seed=0)
    timeout = timeout_bridge.step([0.0] * 8)
    assert timeout["terminated"] is False
    assert timeout["truncated"] is True
    assert timeout["info"]["termination_reason"] == "timeout"

    terminal_bridge = MockUnityBridge(max_steps=1)
    terminal_bridge.reset(seed=0)
    terminal_bridge.state.position[1] = -1.0
    terminal = terminal_bridge.step([0.0] * 8)
    assert terminal["terminated"] is True
    assert terminal["truncated"] is False
    assert terminal["info"]["termination_reason"] == "crash"


class _OneStepEnv:
    """Minimal Gymnasium-shaped environment for bootstrap tests."""

    def __init__(self, *, terminated: bool, truncated: bool) -> None:
        self.terminated = terminated
        self.truncated = truncated
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, shape=(36,), dtype=np.float32
        )

    def reset(self, seed: int | None = None):
        del seed
        return np.zeros(36, dtype=np.float32), {}

    def step(self, action):
        del action
        return (
            np.ones(36, dtype=np.float32),
            2.0,
            self.terminated,
            self.truncated,
            {"catch_success": False},
        )

    def close(self) -> None:
        pass


@pytest.mark.parametrize("agent_class", [PPOAgent, TRPOAgent])
@pytest.mark.parametrize(
    ("terminated", "truncated", "bootstrap"),
    [(False, True, True), (True, False, False)],
)
def test_on_policy_agents_use_final_value_only_on_truncation(
    agent_class, terminated: bool, truncated: bool, bootstrap: bool
) -> None:
    """Truncation bootstraps from the final observation; terminals do not."""
    settings: dict[str, Any] = {
        "max_steps": 1,
        "gamma": 0.9,
        "hidden_sizes": (8, 8),
    }
    if agent_class is PPOAgent:
        settings.update({"epochs": 1, "minibatch_size": 1})
    else:
        settings.update(
            {"cg_iterations": 1, "line_search_steps": 1, "value_epochs": 1}
        )
    agent = agent_class(36, settings)
    agent.update = lambda: 0.0  # type: ignore[method-assign]
    env = _OneStepEnv(terminated=terminated, truncated=truncated)
    stats = agent.run_episode(env, seed=1)
    with torch.no_grad():
        final_value = float(
            agent.value_network(torch.ones(1, 36, dtype=torch.float32)).item()
        )
    expected = 2.0 + (0.9 * final_value if bootstrap else 0.0)
    assert stats["steps"] == 1
    assert agent.buffer.returns[0] == pytest.approx(expected, abs=1e-5)


def test_agent_env_helpers_do_not_require_an_integer_dimension() -> None:
    """A beginner can construct an agent directly with an environment."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": "continuous"}},
        use_unity=False,
        bridge=MockUnityBridge(max_steps=2),
    )
    try:
        agent = PPOAgent(
            env,
            {
                "max_steps": 2,
                "epochs": 1,
                "minibatch_size": 1,
                "hidden_sizes": (8, 8),
            },
        )
        stats = agent.train(episodes=1, seed=2)
        assert len(stats) == 1
        result = agent.evaluate(episodes=1, seed=3, max_steps=2)
        assert result["episodes"] == 1
        assert agent.render() is None
    finally:
        env.close()


def test_alphazero_checkpoint_preserves_search_counters(tmp_path: Path) -> None:
    """Restoring an AlphaZero checkpoint must not reset its MCTS counters."""
    agent = AlphaZeroAgent(36, {**SHORT, "hidden_sizes": (8, 8)})
    agent.search_steps = 123
    agent.model_steps = 45
    path = tmp_path / "alphazero.pt"
    agent.save(path)
    restored = AlphaZeroAgent(36, {**SHORT, "hidden_sizes": (8, 8)})
    restored.load(path)
    assert restored.search_steps == 123
    assert restored.model_steps == 45


def test_model_based_agents_plan_after_checkpoint_restore(tmp_path: Path) -> None:
    """Warm-up gates use persisted steps, so restored checkpoints still plan."""
    pets = PETSAgent(
        36,
        {
            **SHORT,
            "hidden_sizes": (8, 8),
            "model_warmup_steps": 5,
            "horizon": 1,
            "cem_samples": 2,
            "cem_elites": 1,
            "cem_iterations": 1,
        },
    )
    pets.total_steps = 10
    pets_path = tmp_path / "pets.pt"
    pets.save(pets_path)
    restored_pets = PETSAgent(
        36,
        {
            **SHORT,
            "hidden_sizes": (8, 8),
            "model_warmup_steps": 5,
            "horizon": 1,
            "cem_samples": 2,
            "cem_elites": 1,
            "cem_iterations": 1,
        },
    )
    restored_pets.load(pets_path)
    calls: list[bool] = []
    original_score = restored_pets._score_sequences

    def score(observation, sequences, *, stochastic=True):
        calls.append(stochastic)
        return original_score(observation, sequences, stochastic=stochastic)

    restored_pets._score_sequences = score  # type: ignore[method-assign]
    restored_pets.act(np.zeros(36, dtype=np.float32), deterministic=True)
    assert calls == [False]

    alphazero = AlphaZeroAgent(
        36,
        {**SHORT, "hidden_sizes": (8, 8), "model_warmup_steps": 5},
    )
    alphazero.total_steps = 10
    az_path = tmp_path / "alphazero_restore.pt"
    alphazero.save(az_path)
    restored_az = AlphaZeroAgent(
        36,
        {**SHORT, "hidden_sizes": (8, 8), "model_warmup_steps": 5},
    )
    restored_az.load(az_path)
    searched: list[bool] = []
    original_search = restored_az._search

    def search(observation, root_policy, deterministic):
        searched.append(deterministic)
        return original_search(observation, root_policy, deterministic)

    restored_az._search = search  # type: ignore[method-assign]
    restored_az.act(np.zeros(36, dtype=np.float32), deterministic=True)
    assert searched == [True]


def test_alphazero_zero_epoch_dynamics_training_is_a_noop() -> None:
    """A zero-epoch configuration returns zero instead of an unbound local."""
    from chopstick_rl.algorithms.common import Transition

    agent = AlphaZeroAgent(
        36,
        {**SHORT, "hidden_sizes": (8, 8), "model_train_epochs": 0},
    )
    for _ in range(2):
        agent.transitions.add(
            Transition(
                observation=np.zeros(36, dtype=np.float32),
                action=np.zeros(8, dtype=np.float32),
                reward=0.0,
                next_observation=np.zeros(36, dtype=np.float32),
                terminated=False,
                truncated=False,
                info={},
            )
        )
    assert agent.train_dynamics() == 0.0


def test_alphazero_search_is_bounded_and_normalized() -> None:
    """MCTS expands only max_children actions and returns a valid distribution."""
    from chopstick_rl.environment.chopstick_env import DISCRETE_ACTIONS

    config = {
        "mcts_simulations": 3,
        "mcts_depth": 2,
        "max_children": 8,
        "dirichlet_fraction": 0.0,
        "hidden_sizes": (16, 16),
    }
    agent = AlphaZeroAgent(36, config)
    policy = np.full(DISCRETE_ACTIONS, 1.0 / DISCRETE_ACTIONS, dtype=np.float32)
    result = agent._search(np.zeros(36, dtype=np.float32), policy, deterministic=True)
    assert result.shape == (DISCRETE_ACTIONS,)
    assert np.isclose(result.sum(), 1.0)
    assert np.count_nonzero(result) <= 8
    assert agent.search_steps == 3


def test_checkpoint_schema_and_exact_resume(tmp_path: Path) -> None:
    """save() persists schema, optimizer, RNG and counters; load() resumes identically."""
    from chopstick_rl.algorithms.base import CHECKPOINT_FORMAT_VERSION
    from chopstick_rl.algorithms.common import set_seed

    config = {**SHORT, "hidden_sizes": (8, 8), "epochs": 2, "minibatch_size": 2}
    set_seed(11)
    env_a = ChopstickEnv(use_unity=False, bridge=MockUnityBridge(seed=11, max_steps=4))
    env_b = ChopstickEnv(use_unity=False, bridge=MockUnityBridge(seed=11, max_steps=4))
    try:
        agent = PPOAgent(36, config)
        agent.run_episode(env_a, seed=11)

        path = tmp_path / "ppo_resume.pt"
        agent.save(path)

        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
        assert isinstance(payload["library_version"], str) and payload["library_version"]
        assert payload["algorithm"] == "ppo"
        assert payload["observation_size"] == 36
        assert payload["action_size"] == 8
        assert payload["config_hash"] == agent.config_hash()
        assert "optimizer" in payload["optimizers"]
        assert isinstance(payload["schedulers"], dict)
        assert {"python", "numpy", "torch"} <= set(payload["rng_state"])
        assert payload["total_steps"] == agent.total_steps
        assert payload["episodes"] == agent.episodes
        assert payload["model_steps"] == agent.model_steps
        assert payload["search_steps"] == agent.search_steps

        # Snapshot saved parameters and optimizer state, then advance `agent`
        # before creating `restored` so `PPOAgent.__init__` does not mutate the
        # global RNG seen by `agent.run_episode`.
        saved_params = [param.detach().clone() for param in agent.policy.parameters()]
        agent.run_episode(env_a, seed=12)

        restored = PPOAgent(36, config)
        restored.load(path)
        assert restored.total_steps < agent.total_steps
        for param_a, param_b in zip(saved_params, restored.policy.parameters()):
            assert torch.equal(param_a, param_b)
        assert len(restored.optimizer.state_dict()["state"]) > 0

        restored.run_episode(env_b, seed=12)

        for param_a, param_b in zip(agent.policy.parameters(), restored.policy.parameters()):
            assert torch.allclose(param_a, param_b)
        state_a = agent.optimizer.state_dict()["state"]
        state_b = restored.optimizer.state_dict()["state"]
        assert state_a.keys() == state_b.keys()
        for key in state_a:
            assert torch.allclose(state_a[key]["exp_avg"], state_b[key]["exp_avg"])
            assert torch.allclose(state_a[key]["exp_avg_sq"], state_b[key]["exp_avg_sq"])
    finally:
        env_a.close()
        env_b.close()


def test_checkpoint_rejects_incompatible_metadata(tmp_path: Path) -> None:
    """load() rejects mismatched format_version, sizes, and algorithm config."""
    config = {**SHORT, "hidden_sizes": (8, 8)}
    ppo = PPOAgent(36, config)
    path = tmp_path / "ppo.pt"
    ppo.save(path)

    with pytest.raises(ValueError, match="observation_size"):
        PPOAgent(12, config).load(path)

    with pytest.raises(ValueError, match="config_hash"):
        PPOAgent(36, {**config, "learning_rate": 1e-2}).load(path)

    dqn_path = tmp_path / "dqn.pt"
    DQNAgent(36, {**SHORT, "hidden_sizes": (8, 8), "discrete_actions": 27}).save(dqn_path)
    with pytest.raises(ValueError, match="action_size"):
        DQNAgent(36, {**SHORT, "hidden_sizes": (8, 8), "discrete_actions": 9}).load(dqn_path)

    bad_version = torch.load(path, map_location="cpu", weights_only=False)
    bad_version["format_version"] = 999
    bad_path = tmp_path / "bad_version.pt"
    torch.save(bad_version, bad_path)
    with pytest.raises(ValueError, match="format_version"):
        PPOAgent(36, config).load(bad_path)


def test_resume_restores_step_counters(tmp_path: Path) -> None:
    """--resume loads the checkpoint and accumulates agent step counters."""
    import json

    import yaml
    from chopstick_rl.training.train import main

    config = yaml.safe_load((ROOT / "python" / "configs" / "ppo.yaml").read_text(encoding="utf-8"))
    config["algorithm"]["max_steps"] = 3
    config["algorithm"]["minibatch_size"] = 2
    config_path = tmp_path / "ppo_short.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "run"
    common = [
        "--algorithm",
        "ppo",
        "--config",
        str(config_path),
        "--episodes",
        "1",
        "--max-steps",
        "3",
        "--use-mock",
        "--output-dir",
        str(output),
    ]
    assert main(common) == 0
    first_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert main([*common, "--resume"]) == 0
    resumed_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert resumed_summary["agent_total_steps"] > first_summary["agent_total_steps"]

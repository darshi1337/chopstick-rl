"""Contract tests for the public ``chopstick`` facade and Gymnasium registration."""

from __future__ import annotations

import chopstick
import gymnasium as gym
import numpy as np
import pytest
from chopstick_rl.environment.chopstick_env import DISCRETE_ACTIONS, ChopstickEnv
from gymnasium.utils.env_checker import check_env

ENV_ID = "SuperHeavyCatch-v0"


def test_registration_supports_gymnasium_make() -> None:
    """Importing chopstick registers the id for Gymnasium itself."""
    assert ENV_ID in gym.envs.registry
    env = gym.make(ENV_ID, use_unity=False)
    try:
        assert isinstance(env.unwrapped, ChopstickEnv)
        assert env.render_mode is None
    finally:
        env.close()


@pytest.mark.parametrize("control_mode", ["continuous", "discrete"])
def test_gymnasium_env_checker_passes_for_direct_and_wrapped_envs(
    control_mode: str,
) -> None:
    """The public environment satisfies Gymnasium's standard API checker."""
    config = {"environment": {"control_mode": control_mode}}
    direct = chopstick.make(ENV_ID, use_unity=False, config=config)
    wrapped = gym.make(ENV_ID, use_unity=False, config=config)
    try:
        check_env(direct, skip_render_check=True)
        # Gymnasium recommends checking the raw environment when wrappers are
        # present; checking the wrapper itself emits its standard wrapper warning.
        check_env(wrapped.unwrapped, skip_render_check=True)
    finally:
        direct.close()
        wrapped.close()


def test_public_episode_contract() -> None:
    """The documented reset/step/get_observation/render/close flow works."""
    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        with pytest.raises(RuntimeError, match="reset"):
            env.get_observation()

        observation, info = env.reset(seed=42)
        assert observation.shape == env.observation_space.shape == (36,)
        assert observation.dtype == np.float32
        assert env.observation_space.contains(observation)
        assert isinstance(info, dict)
        np.testing.assert_array_equal(env.get_observation(), observation)

        next_observation, reward, terminated, truncated, step_info = env.step(
            env.action_space.sample()
        )
        assert next_observation.shape == (36,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(step_info, dict)
        assert env.get_observation().shape == (36,)
        assert env.render() is None
    finally:
        env.close()


def test_discrete_mode_uses_the_documented_grid() -> None:
    """Discrete control exposes the 3^8 action grid and accepts an int."""
    env = chopstick.make(
        ENV_ID,
        use_unity=False,
        config={"environment": {"control_mode": "discrete"}},
    )
    try:
        assert isinstance(env.action_space, gym.spaces.Discrete)
        assert env.action_space.n == DISCRETE_ACTIONS
        env.reset(seed=1)
        _, _, terminated, truncated, _ = env.step(0)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_invalid_continuous_action_shape_fails_before_stepping() -> None:
    """A malformed action is rejected locally, not sent to Unity."""
    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        env.reset(seed=1)
        with pytest.raises(ValueError, match="shape"):
            env.step([0.0] * 7)
        with pytest.raises(ValueError, match="shape"):
            env.step(np.zeros((8, 1), dtype=np.float32))
    finally:
        env.close()


def test_invalid_continuous_action_values_fail_before_stepping() -> None:
    """Non-finite and out-of-range actions never reach the bridge."""
    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        env.reset(seed=1)
        with pytest.raises(ValueError, match="non-finite"):
            env.step([float("nan")] + [0.0] * 7)
        with pytest.raises(ValueError, match="outside the continuous action space"):
            env.step([1.5] + [0.0] * 7)
        with pytest.raises(ValueError, match="outside the continuous action space"):
            env.step([0.5, 1.5] + [0.0] * 6)
    finally:
        env.close()


def test_discrete_mode_rejects_a_non_integer_action() -> None:
    """Discrete control requires an integer index, not a float."""
    env = chopstick.make(
        ENV_ID,
        use_unity=False,
        config={"environment": {"control_mode": "discrete"}},
    )
    try:
        env.reset(seed=1)
        with pytest.raises(TypeError, match="integer"):
            env.step(3.0)
        with pytest.raises(ValueError, match="discrete action"):
            env.step(DISCRETE_ACTIONS)
    finally:
        env.close()


def test_reset_seed_reproduces_the_initial_observation() -> None:
    """The public seed contract is deterministic against the mock bridge."""
    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        first, _ = env.reset(seed=123)
        second, _ = env.reset(seed=123)
        np.testing.assert_array_equal(first, second)
    finally:
        env.close()


def test_unknown_reset_options_fail_loudly() -> None:
    """Reserved options are rejected instead of being silently ignored."""
    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        with pytest.raises(ValueError, match="options.initial_altitude: unknown key"):
            env.reset(seed=1, options={"initial_altitude": 250.0})
    finally:
        env.close()


def test_unsupported_render_mode_fails_loudly() -> None:
    """Only the documented human/Unity render mode is accepted."""
    with pytest.raises(ValueError, match="render_mode"):
        chopstick.make(ENV_ID, use_unity=False, render_mode="rgb_array")


def test_external_agent_can_use_the_public_api() -> None:
    """A user-defined agent needs no CHOPSTICK internals to train."""

    class CountingAgent:
        def __init__(self, observation_space, action_space) -> None:
            self.observation_space = observation_space
            self.action_space = action_space
            self.steps = 0

        def select_action(self, observation: np.ndarray) -> object:
            del observation
            return self.action_space.sample()

        def train(self, env: gym.Env, total_timesteps: int = 8, seed: int = 0) -> int:
            observation, _ = env.reset(seed=seed)
            for _ in range(total_timesteps):
                observation, _, terminated, truncated, _ = env.step(
                    self.select_action(observation)
                )
                self.steps += 1
                if terminated or truncated:
                    break
            return self.steps

    env = chopstick.make(ENV_ID, use_unity=False)
    try:
        agent = CountingAgent(env.observation_space, env.action_space)
        assert agent.train(env, total_timesteps=3) == 3
    finally:
        env.close()


def test_convenience_modules_public_api_workflow() -> None:
    """External agents can import and compose spaces, rewards, and wrappers."""
    obs_space = chopstick.spaces.make_observation_space()
    act_space = chopstick.spaces.make_action_space("continuous")
    env = chopstick.wrappers.EpisodeMetricsWrapper(
        chopstick.wrappers.ClipContinuousAction(
            chopstick.make(ENV_ID, use_unity=False)
        )
    )
    try:
        assert env.observation_space == obs_space
        assert env.action_space == act_space
        obs, info = env.reset(seed=42)
        assert obs_space.contains(obs)
        assert chopstick.rewards.extract_reward_breakdown(info)
        _, reward, _, _, step_info = env.step(act_space.sample())
        assert reward == pytest.approx(
            chopstick.rewards.sum_reward_components(step_info)
        )
    finally:
        env.close()

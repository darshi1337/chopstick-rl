"""Round-trip integration tests for the Unity <-> Python UDP bridge.

A local mock server speaks the exact protocol implemented by ChopstickBridge.cs,
so these tests exercise real sockets without requiring the Unity Editor.
"""

from __future__ import annotations

import numpy as np
import pytest
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import (
    TARGET,
    MockUnityBridge,
    MockUnityServer,
    _observation,
    free_port,
)
from chopstick_rl.environment.unity_bridge import (
    BridgeConfig,
    BridgeProtocolError,
    BridgeTimeoutError,
    UnityBridge,
)
from chopstick_rl.utilities.reference_dynamics import RocketState


@pytest.fixture
def server() -> MockUnityServer:
    """Run a mock Unity worker on a free UDP port."""
    instance = MockUnityServer(free_port(), MockUnityBridge(seed=7))
    instance.start()
    yield instance
    instance.stop()


def test_reset_round_trip(server: MockUnityServer) -> None:
    """reset() returns a normalized 36-float observation."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge:
        response = bridge.reset(seed=7)
    assert len(response["observation"]) == 36
    assert response["episode_id"] == 1
    assert response["step_index"] == 0
    assert isinstance(response["info"], dict)


def test_step_action_round_trip(server: MockUnityServer) -> None:
    """step(action) returns reward, flags and diagnostics."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge:
        bridge.reset(seed=7)
        response = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert response["step_index"] == 1
    assert isinstance(response["reward"], float)
    assert isinstance(response["terminated"], bool)
    assert isinstance(response["truncated"], bool)
    assert "catch_success" in response["info"]


def test_timeout_is_reported() -> None:
    """A silent worker produces an explicit timeout, never a fake reward."""
    port = free_port()
    with (
        UnityBridge(BridgeConfig(port=port, timeout_seconds=0.2)) as bridge,
        pytest.raises(BridgeTimeoutError),
    ):
        bridge.reset(seed=1)


def test_env_with_mock_bridge() -> None:
    """ChopstickEnv satisfies the Gymnasium API against the mock bridge."""
    env = ChopstickEnv(config={"environment": {"control_mode": "continuous"}}, use_unity=False)
    observation, info = env.reset(seed=42)
    assert observation.shape == (36,)
    assert env.observation_space.contains(observation)
    assert "termination_reason" in info
    next_observation, reward, terminated, truncated, step_info = env.step(
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    assert next_observation.shape == (36,)
    assert isinstance(reward, float)
    assert not (terminated and truncated)
    assert "reward_progress" in step_info
    env.close()


def test_env_discrete_mode() -> None:
    """Discrete algorithms receive an int and emit eight physical controls."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": "discrete"}}, use_unity=False
    )
    observation, _ = env.reset(seed=3)
    assert observation.shape == (36,)
    _, _, terminated, truncated, _ = env.step(364)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    env.close()


def test_env_rejects_bad_packets() -> None:
    """A malformed bridge response is rejected loudly."""
    with pytest.raises(BridgeProtocolError):
        UnityBridge._validate({"observation": [0.0] * 3})


def test_stale_observation_version_is_rejected() -> None:
    """A Unity build with the old observation schema fails with a clear error."""
    response = {
        "episode_id": 1,
        "step_index": 0,
        "observation": [0.0] * 36,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "info": {"observation_version": 1},
    }
    with pytest.raises(BridgeProtocolError, match="observation_version"):
        UnityBridge._validate(response)


def test_stale_episode_and_step_indices_are_rejected() -> None:
    """Late or duplicate packets cannot be mistaken for the current step."""
    response = {
        "episode_id": 1,
        "step_index": 2,
        "observation": [0.0] * 36,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "info": {"observation_version": 2},
    }
    with pytest.raises(BridgeProtocolError, match="stale.*episode"):
        UnityBridge._validate(response, expected_episode_id=2)
    with pytest.raises(BridgeProtocolError, match="step_index"):
        UnityBridge._validate(response, expected_step_index=3)
    response["observation"][0] = float("nan")
    with pytest.raises(BridgeProtocolError, match="non-finite"):
        UnityBridge._validate(response)


def test_mock_reward_components_and_arm_state_match_the_contract() -> None:
    """The mock mirrors cumulative reward, components and arm-angle signs."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": "continuous"}}, use_unity=False
    )
    try:
        observation, _ = env.reset(seed=5)
        assert observation[27] == pytest.approx(1.0)
        assert observation[28] == pytest.approx(-1.0)
        total = 0.0
        info = {}
        for _ in range(3):
            _, reward, terminated, truncated, info = env.step(
                [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            )
            total += reward
            if terminated or truncated:
                break
        assert total == pytest.approx(info["episode_reward"], abs=1e-6)
        component_sum = sum(
            float(info[key])
            for key in (
                "reward_progress",
                "reward_alignment",
                "reward_orientation",
                "reward_velocity",
                "reward_angular",
                "reward_fuel",
                "reward_time",
                "reward_descent",
                "reward_lateral_velocity",
                "reward_action",
                "reward_terminal",
            )
        )
        assert component_sum == pytest.approx(reward, abs=1e-6)
    finally:
        env.close()

    closed = _observation(
        RocketState(position=TARGET.copy()), arms_closed=True
    )
    assert closed[27:30] == pytest.approx([0.0, 0.0, 1.0])


def test_explicit_arm_command_produces_a_latched_mock_catch(
    server: MockUnityServer,
) -> None:
    """The optional bridge command drives travel, dwell and the final latch."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge:
        bridge.reset(seed=7)
        server.bridge.state = RocketState(position=np.array([18.0, 8.0, 0.0]))
        response = {}
        for _ in range(220):
            response = bridge.step(
                [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                arm_closed=True,
            )
            if response["terminated"]:
                break

    assert response["info"]["catch_success"] is True
    assert response["info"]["termination_reason"] == "catch_validated"
    assert response["observation"][27:30] == pytest.approx([0.0, 0.0, 1.0])
    np.testing.assert_array_equal(server.bridge.state.velocity, np.zeros(3))
    assert server.bridge.mechanism.caught

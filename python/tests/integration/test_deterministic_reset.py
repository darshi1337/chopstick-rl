"""Deterministic reset and counter semantics across env and mock UDP bridge."""

from __future__ import annotations

import numpy as np
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import (
    MockUnityBridge,
    MockUnityServer,
    free_port,
)
from chopstick_rl.environment.unity_bridge import BridgeConfig, UnityBridge
from chopstick_rl.utilities.reference_dynamics import RocketState


def _make_env() -> ChopstickEnv:
    return ChopstickEnv(config={"environment": {"control_mode": "continuous"}}, use_unity=False)


def test_same_seed_produces_identical_reset_observation() -> None:
    """Repeated resets with the same seed return bit-identical observations."""
    env = _make_env()
    try:
        first, _ = env.reset(seed=123)
        second, _ = env.reset(seed=123)
    finally:
        env.close()
    np.testing.assert_array_equal(first, second)


def test_different_seeds_produce_different_reset_observations() -> None:
    """Distinct seeds produce distinct initial booster perturbations."""
    env = _make_env()
    try:
        first, _ = env.reset(seed=1)
        second, _ = env.reset(seed=2)
    finally:
        env.close()
    assert not np.array_equal(first, second)


def test_fresh_and_reused_env_match_on_same_seed() -> None:
    """A fresh environment and a reused stepped environment reset identically."""
    reused = _make_env()
    fresh = _make_env()
    try:
        reused.reset(seed=99)
        reused.step([0.5, 0.2, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        reused_obs, _ = reused.reset(seed=7)
        fresh_obs, _ = fresh.reset(seed=7)
    finally:
        reused.close()
        fresh.close()
    np.testing.assert_array_equal(reused_obs, fresh_obs)


def test_reset_after_terminated_episode_restores_clean_state() -> None:
    """Resetting after a terminal catch clears step counter, reward, and arms."""
    bridge = MockUnityBridge(seed=11)
    bridge.reset(seed=11)
    bridge.state = RocketState(position=np.array([18.0, 8.0, 0.0]))
    response: dict = {}
    for _ in range(220):
        response = bridge.step(
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            arm_closed=True,
        )
        if response["terminated"]:
            break
    assert response["terminated"] is True
    prev_episode_id = response["episode_id"]

    after = bridge.reset(seed=11)
    assert after["episode_id"] == prev_episode_id + 1
    assert after["step_index"] == 0
    assert after["terminated"] is False
    assert after["truncated"] is False
    assert after["info"]["episode_reward"] == 0.0
    assert after["observation"][27:30] == [1.0, -1.0, 0.0]


def test_udp_bridge_reset_increments_episode_and_resets_step_index() -> None:
    """Over UDP, each reset increments episode_id and restarts step_index at 0."""
    server = MockUnityServer(free_port(), MockUnityBridge(seed=0))
    server.start()
    try:
        with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge:
            r1 = bridge.reset(seed=42)
            assert r1["episode_id"] == 1
            assert r1["step_index"] == 0

            s1 = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert s1["episode_id"] == 1
            assert s1["step_index"] == 1

            r2 = bridge.reset(seed=42)
            assert r2["episode_id"] == 2
            assert r2["step_index"] == 0
            assert r2["observation"] == r1["observation"]

            s2 = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert s2["episode_id"] == 2
            assert s2["step_index"] == 1
    finally:
        server.stop()

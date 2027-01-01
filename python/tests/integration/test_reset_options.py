"""Per-episode reset options: shared fixtures, mock physics and the UDP path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import (
    MockUnityBridge,
    MockUnityServer,
    free_port,
)
from chopstick_rl.environment.reset_options import resolve_reset_options
from chopstick_rl.environment.unity_bridge import (
    BridgeConfig,
    BridgeProtocolError,
    UnityBridge,
)

FIXTURES = json.loads(
    (Path(__file__).resolve().parents[3] / "contracts" / "reset_options.json").read_text()
)
HARD = {"version": 1, "preset": "hard"}
NO_THRUST = [0.0] * 8


@pytest.mark.parametrize("case", FIXTURES["valid"], ids=lambda case: case["name"])
def test_shared_valid_cases(case: dict) -> None:
    assert resolve_reset_options(case["options"]) == case["resolved"]


@pytest.mark.parametrize("case", FIXTURES["invalid"], ids=lambda case: case["name"])
def test_shared_invalid_cases_name_the_field(case: dict) -> None:
    with pytest.raises(ValueError) as error:
        resolve_reset_options(case["options"])
    assert str(error.value).startswith(case["path"] + ":")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 10**400])
def test_non_finite_numbers_are_rejected(value: float) -> None:
    with pytest.raises(ValueError, match=r"^options\.wind\.max_speed:"):
        resolve_reset_options({"version": 1, "wind": {"max_speed": value}})


def test_empty_options_leave_the_default_reset_and_step_unchanged() -> None:
    env = ChopstickEnv(use_unity=False)
    plain, _ = env.reset(seed=5)
    plain_step = env.step(NO_THRUST)[0]
    for options in ({}, {"version": 1}, {"version": 1, "preset": "nominal"}):
        observation, _ = env.reset(seed=5, options=options)
        np.testing.assert_array_equal(observation, plain)
        np.testing.assert_array_equal(env.step(NO_THRUST)[0], plain_step)


def test_overrides_apply_reproducibly_and_do_not_persist() -> None:
    env = ChopstickEnv(use_unity=False)
    default, _ = env.reset(seed=3)
    options = {
        "version": 1,
        "initial_state": {
            "position": [0.0, 250.0, 0.0],
            "velocity": [1.0, -20.0, 0.0],
            "tilt_degrees": 6.0,
            "fuel_fraction": 0.5,
        },
        "wind": {"max_speed": 10.0},
    }
    first, info = env.reset(seed=3, options=options)
    first_step = env.step(NO_THRUST)
    second, _ = env.reset(seed=3, options=options)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_step[0], env.step(NO_THRUST)[0])
    assert first[1] == pytest.approx(2.5, abs=0.01)
    assert first[4] == pytest.approx(-0.2)
    assert first[13] == pytest.approx(0.5)
    assert info["orientation_error"] == pytest.approx(6.0)
    assert first_step[4]["fuel_used"] == 0.0
    assert np.any(first[30:33])
    np.testing.assert_array_equal(env.reset(seed=3)[0], default)


def test_seed_option() -> None:
    env = ChopstickEnv(use_unity=False)
    expected, _ = env.reset(seed=11)
    observation, _ = env.reset(options={"version": 1, "seed": 11})
    np.testing.assert_array_equal(observation, expected)
    with pytest.raises(ValueError, match=r"^options\.seed:"):
        env.reset(seed=12, options={"version": 1, "seed": 11})


def test_options_over_udp() -> None:
    server = MockUnityServer(free_port())
    server.start()
    try:
        with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge:
            response = bridge.reset(1, options=HARD)
            assert response["observation"] == MockUnityBridge().reset(1, options=HARD)["observation"]
            # The server rejects bad options itself, without starting an episode.
            episode = server.bridge.episode_id
            with pytest.raises(BridgeProtocolError, match=r"options\.wind\.max_speed"):
                bridge.reset(1, options={"version": 1, "wind": {"max_speed": -1}})
            assert server.bridge.episode_id == episode
    finally:
        server.stop()


def test_bridge_rejects_a_server_that_ignores_options() -> None:
    class IgnoresOptions(MockUnityBridge):
        def exchange(self, **kwargs):
            kwargs.pop("reset_options", None)
            return super().exchange(**kwargs)

    server = MockUnityServer(free_port(), IgnoresOptions())
    server.start()
    try:
        with (
            UnityBridge(BridgeConfig(port=server.port, timeout_seconds=2.0)) as bridge,
            pytest.raises(BridgeProtocolError, match="did not apply reset options"),
        ):
            bridge.reset(1, options=HARD)
    finally:
        server.stop()

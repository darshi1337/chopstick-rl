"""Keep contracts/environment.json, Python constants, and C# scripts in sync."""

from __future__ import annotations

import json
import re
from pathlib import Path

from chopstick_rl.environment.chopstick_env import (
    DISCRETE_ACTIONS,
    OBSERVATION_SANITY_HIGH,
    OBSERVATION_SANITY_LOW,
    REQUIRED_INFO_KEYS,
)
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    EXPECTED_OBSERVATION_VERSION,
    OBSERVATION_SIZE,
)

ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = ROOT / "contracts" / "environment.json"
OBS_BUILDER_CS = (
    ROOT / "unity" / "Chopstick" / "Assets" / "Scripts" / "Environment" / "ObservationBuilder.cs"
)
BRIDGE_CS = (
    ROOT / "unity" / "Chopstick" / "Assets" / "Scripts" / "Communication" / "ChopstickBridge.cs"
)


def _load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def test_contract_schema_is_self_consistent() -> None:
    """Channel and action definitions cover every index without gaps or duplicates."""
    contract = _load_contract()
    covered = [idx for ch in contract["channels"] for idx in ch["indices"]]
    assert covered == list(range(contract["observation_size"]))
    action_indices = [item["index"] for item in contract["actions"]]
    assert action_indices == list(range(contract["action_size"]))
    assert contract["discrete_levels"] ** contract["action_size"] == contract["discrete_actions"]


def test_python_constants_match_contract() -> None:
    """Python bridge and Gymnasium wrapper constants match contracts/environment.json."""
    contract = _load_contract()
    assert OBSERVATION_SIZE == contract["observation_size"]
    assert ACTION_SIZE == contract["action_size"]
    assert EXPECTED_OBSERVATION_VERSION == contract["observation_version"]
    assert DISCRETE_ACTIONS == contract["discrete_actions"]
    assert [OBSERVATION_SANITY_LOW, OBSERVATION_SANITY_HIGH] == contract["observation_sanity_range"]
    assert list(REQUIRED_INFO_KEYS) == contract["required_info_keys"]


def test_csharp_scripts_match_contract() -> None:
    """Unity ObservationBuilder.cs and ChopstickBridge.cs match contracts/environment.json."""
    contract = _load_contract()
    obs_source = OBS_BUILDER_CS.read_text(encoding="utf-8")
    alloc_match = re.search(r"new float\[(\d+)\]", obs_source)
    assert alloc_match is not None
    assert int(alloc_match.group(1)) == contract["observation_size"]
    assigned = [int(i) for i in re.findall(r"observation\[(\d+)\]\s*=", obs_source)]
    assert sorted(set(assigned)) == list(range(contract["observation_size"]))

    bridge_source = BRIDGE_CS.read_text(encoding="utf-8")
    version_match = re.search(r"observation_version\s*=\s*(\d+)", bridge_source)
    assert version_match is not None
    assert int(version_match.group(1)) == contract["observation_version"]
    action_match = re.search(r"request\.action\.Length\s*<\s*(\d+)", bridge_source)
    assert action_match is not None
    assert int(action_match.group(1)) == contract["action_size"]


def test_schema_reports_invalid_fields() -> None:
    import pytest
    from jsonschema import Draft202012Validator, ValidationError

    schema = json.loads(CONTRACT_PATH.with_suffix(".schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    contract = _load_contract()
    validator.validate(contract)
    contract["actions"][2]["range"][0] = "zero"
    with pytest.raises(ValidationError) as error:
        validator.validate(contract)
    assert list(error.value.path) == ["actions", 2, "range", 0]


def test_observation_semantics() -> None:
    import numpy as np
    import pytest
    from chopstick_rl.environment.mock_unity import (
        TARGET,
        Control,
        MockUnityBridge,
        _observation,
    )

    bridge = MockUnityBridge()
    bridge.reset(5)
    state = bridge.state
    state.position[:] = [11, 31, -4]
    state.velocity[:] = [-5, 9, 7]
    state.angular_velocity[:] = [1, -2, 3]
    state.quaternion[:] = np.array([1, 2, 3, 4]) / np.sqrt(30)
    state.fuel = 87500
    actual = _observation(state, False, Control(fin_pitch=0.25, fin_yaw=-0.75))
    pressure = 0.5 * 1.225 * np.exp(-31 / 8500) * 155
    expected = {
        "rocket_position": state.position / 100,
        "linear_velocity": state.velocity / 100,
        "orientation_quaternion": state.quaternion,
        "angular_velocity": state.angular_velocity / 5,
        "fuel_remaining": [0.25],
        "target_position": TARGET / 100,
        "relative_position": (state.position - TARGET) / 100,
        "linear_velocity_duplicate": state.velocity / 100,
        "target_orientation_quaternion": [0, 0, 0, 1],
        "arm_state": [1, -1, 0],
        "wind": [0, 0, 0],
        "fin_pitch": [0.25],
        "fin_yaw": [-0.75],
        "dynamic_pressure": [pressure / 10000],
    }
    channels = _load_contract()["channels"]
    assert [c["name"] for c in channels] == list(expected)
    for channel in channels:
        values = [actual[i] for i in channel["indices"]]
        assert values == pytest.approx(expected[channel["name"]]), channel["name"]


def test_action_mapping_and_info() -> None:
    from dataclasses import fields

    from chopstick_rl.environment.mock_unity import Control, MockUnityBridge

    contract = _load_contract()
    bridge = MockUnityBridge()
    source = BRIDGE_CS.with_name("ActionControlSource.cs").read_text()
    control = next(OBS_BUILDER_CS.parents[1].rglob("RocketControl.cs")).read_text()
    assert re.findall(r"action\[(\d+)\]", source) == list("01234567")
    names = [f.name for f in fields(Control)]
    assert len(names) == 8
    required = set(contract["required_info_keys"])
    info = re.search(r"return new BridgeInfo\s*\{([^}]+)\}", BRIDGE_CS.read_text())
    assert info is not None
    assert required <= set(re.findall(r"^\s*(\w+)\s*=", info[1], re.MULTILINE))
    for i, action in enumerate(contract["actions"]):
        assert action["name"] == ("main_throttle" if i == 0 else names[i])
        assert action["range"] == ([0, 1] if i == 0 else [-1, 1])
        name = re.sub(r"_(.)", lambda m: m[1].upper(), names[i])
        clamp = f"Clamp01({name})" if not i else f"Clamp({name}, -1f, 1f)"
        assert f"this.{name} = Mathf.{clamp};" in control
        for limit in action["range"]:
            values = [0.0] * 8
            values[i] = limit
            assert required <= bridge.reset(17)["info"].keys()
            result = bridge.step(values)
            assert required <= result["info"].keys()
            assert result["observation"][33:35] == values[6:8]


def test_unity_channel_sources_and_normalization() -> None:
    """Match the actual RHS for every slot, ignoring layout and comments."""
    source = re.sub(r"//.*", "", OBS_BUILDER_CS.read_text())
    assignments = {
        int(i): re.sub(r"\s+", "", rhs)
        for i, rhs in re.findall(r"observation\[(\d+)\]\s*=\s*([^;]+);", source)
    }

    def vector(name: str, scale: str) -> list[str]:
        return [f"{name}.{axis}/{scale}" for axis in "xyz"]

    velocity = vector("velocity", "config.velocityScale")
    position = "divide by positionScale"
    speed = "divide by velocityScale"
    rotation = "unit norm (x,y,z,w)"
    expected = {
        "rocket_position": (position, vector("position", "config.positionScale")),
        "linear_velocity": (speed, velocity),
        "orientation_quaternion": (rotation, [f"rotation.{axis}" for axis in "xyzw"]),
        "angular_velocity": ("divide by angularScale", vector("angular", "config.angularScale")),
        "fuel_remaining": ("fraction [0, 1]", ["rocket.FuelFraction"]),
        "target_position": (position, vector("targetCenter", "config.positionScale")),
        "relative_position": (position, vector("relativePosition", "config.positionScale")),
        "linear_velocity_duplicate": (speed, velocity),
        "target_orientation_quaternion": (rotation, ["0f", "0f", "0f", "1f"]),
        "arm_state": (
            "normalized arm angles and engagement flag",
            [f"arms[{i}]" for i in range(3)],
        ),
        "wind": ("divide by maxWindSpeed", vector("windVector", "maxWindSpeed")),
        "fin_pitch": ("[-1, 1]", ["rocket.FinPitchNormalized"]),
        "fin_yaw": ("[-1, 1]", ["rocket.FinYawNormalized"]),
        "dynamic_pressure": (
            "divide by dynamicPressureScale",
            ["rocket.DynamicPressure/config.dynamicPressureScale"],
        ),
    }
    for channel in _load_contract()["channels"]:
        rule, expressions = expected[channel["name"]]
        assert channel["normalization"] == rule
        assert [assignments[i] for i in channel["indices"]] == expressions, channel["name"]

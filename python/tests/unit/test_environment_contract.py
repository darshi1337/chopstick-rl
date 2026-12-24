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

"""Keep contracts/bridge_protocol.schema.json in step with Python, C# and the mock."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from chopstick_rl.environment.chopstick_env import (
    ChopstickEnv,
    EnvironmentProtocolError,
)
from chopstick_rl.environment.mock_unity import MockUnityBridge, MockUnityServer, free_port
from chopstick_rl.environment.unity_bridge import (
    BridgeConfig,
    BridgeProtocolError,
    UnityBridge,
)
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
CONTRACTS = ROOT / "contracts"
SCHEMA = json.loads((CONTRACTS / "bridge_protocol.schema.json").read_text(encoding="utf-8"))
EXAMPLES = json.loads((CONTRACTS / "bridge_protocol.examples.json").read_text(encoding="utf-8"))
ENVIRONMENT = json.loads((CONTRACTS / "environment.json").read_text(encoding="utf-8"))
COMMUNICATION = ROOT / "unity" / "Chopstick" / "Assets" / "Scripts" / "Communication"
DEFS = SCHEMA["$defs"]
VALID = {example["name"]: example for example in EXAMPLES["valid"]}


def _is_valid(message: str, payload: Any) -> bool:
    return Draft202012Validator({"$ref": f"#/$defs/{message}", "$defs": DEFS}).is_valid(payload)


def _assert_valid(message: str, payload: Any) -> None:
    Draft202012Validator({"$ref": f"#/$defs/{message}", "$defs": DEFS}).validate(payload)


def _not_json(constant: str) -> None:
    raise AssertionError(f"{constant} is not JSON")


def _load(raw: bytes) -> Any:
    return json.loads(raw.decode("utf-8"), parse_constant=_not_json)


def _malformed(case: dict[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(VALID[case["base"]]["payload"])
    *parents, last = case["path"]
    target = payload
    for key in parents:
        target = target[key]
    if case.get("remove"):
        del target[last]
    else:
        target[last] = case["value"]
    return payload


def _runtime_rejects(message: str, payload: Any) -> bool:
    """Say whether the code that receives this message refuses it."""
    if message.endswith("_request"):
        server = MockUnityServer(free_port())
        try:
            server.bridge.episode_id = 0 if message == "reset_request" else 1
            server.bridge.step_index = 0 if message == "reset_request" else 3
            server._parse_request(json.dumps(payload).encode("utf-8"))
        except (KeyError, TypeError, ValueError):
            return True
        finally:
            server.stop()
        return False
    try:
        UnityBridge._validate(payload)
        ChopstickEnv._validate(payload, require_step_fields=True)
    except (BridgeProtocolError, EnvironmentProtocolError):
        return True
    return False


def _shape(node: Any, *, names: bool = False) -> Any:
    """Drop the text that does not change which messages are valid."""
    if isinstance(node, dict):
        return {
            key: _shape(value, names=key in ("properties", "$defs"))
            for key, value in node.items()
            if names or key not in ("$id", "title", "description")
        }
    return [_shape(item) for item in node] if isinstance(node, list) else node


def _csharp_fields(class_name: str) -> dict[str, str]:
    source = (COMMUNICATION / "BridgeProtocol.cs").read_text(encoding="utf-8")
    body = re.search(rf"class {class_name}\s*\{{(.*?)\}}", source, re.DOTALL)
    assert body is not None, class_name
    return {name: kind for kind, name in re.findall(r"public ([\w\[\]]+) (\w+);", body[1])}


def _schema_kind(node: dict[str, Any]) -> str:
    """Name the C# type that carries this schema node."""
    reference = node.get("$ref", "").rsplit("/", 1)[-1]
    by_reference = {
        "int32": "int",
        "float32": "float",
        "action": "float[]",
        "observation": "float[]",
        "info": "BridgeInfo",
    }
    if reference:
        return by_reference[reference]
    sample = node["const"] if "const" in node else node["enum"][0] if "enum" in node else None
    if isinstance(sample, bool) or node.get("type") == "boolean":
        return "bool"
    return "string" if isinstance(sample, str) else "int"


def test_schema_is_valid() -> None:
    Draft202012Validator.check_schema(SCHEMA)


@pytest.mark.parametrize("name", VALID)
def test_valid_examples(name: str) -> None:
    example = VALID[name]
    _assert_valid(example["message"], example["payload"])
    Draft202012Validator(SCHEMA).validate(example["payload"])
    if example["message"] != "error_reply":
        assert not _runtime_rejects(example["message"], example["payload"])


@pytest.mark.parametrize("case", EXAMPLES["malformed"], ids=lambda case: case["name"])
def test_malformed_examples(case: dict[str, Any]) -> None:
    payload = _malformed(case)
    schema_accepts = not case.get("schema_rejects", True)
    assert _is_valid(case["message"], payload) is schema_accepts
    assert Draft202012Validator(SCHEMA).is_valid(payload) is schema_accepts
    assert _runtime_rejects(case["message"], payload) is case["runtime_rejects"]


def test_every_integer_field_has_a_case_written_as_a_float() -> None:
    """JSON Schema accepts 1.0 as an integer, but the Python receivers refuse it."""
    expected = {
        (message, name)
        for message in ("reset_request", "step_request", "response", "info")
        for name, node in DEFS[message]["properties"].items()
        if _schema_kind(node) == "int"
    }
    covered = {
        ("info" if case["path"][0] == "info" else case["message"], case["path"][-1])
        for case in EXAMPLES["malformed"]
        if not case.get("schema_rejects", True)
    }
    assert covered == expected


@pytest.mark.parametrize("message", ["reset_request", "step_request", "response", "info"])
def test_fields_match_csharp(message: str) -> None:
    class_name = {"response": "BridgeResponse", "info": "BridgeInfo"}.get(message, "BridgeRequest")
    fields = {name: _schema_kind(node) for name, node in DEFS[message]["properties"].items()}
    assert fields == _csharp_fields(class_name)


def test_termination_reasons_match_csharp() -> None:
    source = (COMMUNICATION / "ChopstickBridge.cs").read_text(encoding="utf-8")
    expression = re.search(r"string reason = (.*?);", source, re.DOTALL)
    assert expression is not None
    reasons = DEFS["info"]["properties"]["termination_reason"]["enum"]
    assert sorted(reasons) == sorted(["", *re.findall(r'"(\w+)"', expression[1])])


def test_limits_match_environment_contract() -> None:
    channels = DEFS["action"]["prefixItems"]
    assert [
        {"name": item["description"], "range": [item["minimum"], item["maximum"]]}
        for item in channels
    ] == [{"name": item["name"], "range": item["range"]} for item in ENVIRONMENT["actions"]]
    assert DEFS["action"]["minItems"] == ENVIRONMENT["action_size"]
    observation = DEFS["observation"]
    size = ENVIRONMENT["observation_size"]
    assert (observation["minItems"], observation["maxItems"]) == (size, size)
    assert [
        observation["items"]["minimum"],
        observation["items"]["maximum"],
    ] == ENVIRONMENT["observation_sanity_range"]
    info = DEFS["info"]
    assert info["required"] == ENVIRONMENT["required_info_keys"]
    version = info["properties"]["observation_version"]["const"]
    assert version == ENVIRONMENT["observation_version"]


def test_messages_on_the_wire_match_schema() -> None:
    """Record real datagrams between UnityBridge and the mock server."""
    sent: list[bytes] = []
    received: list[bytes] = []
    port = free_port()
    server = MockUnityServer(port, MockUnityBridge(max_steps=3))
    server.start()
    with UnityBridge(BridgeConfig(port=port, timeout_seconds=5.0)) as bridge:
        real = bridge.socket

        class Recorder:
            def sendto(self, data: bytes, address: Any) -> int:
                sent.append(data)
                return real.sendto(data, address)

            def recvfrom(self, size: int) -> tuple[bytes, Any]:
                raw, address = real.recvfrom(size)
                received.append(raw)
                return raw, address

            def close(self) -> None:
                real.close()

        bridge.socket = Recorder()  # type: ignore[assignment]
        try:
            bridge.reset(seed=7)
            bridge.step([0.5] * 8)
            bridge.step([1.0, *[-1.0] * 7], arm_closed=True)
            last = bridge.step([0.0] * 8, arm_closed=False)
            bridge.step_index = 99
            with pytest.raises(BridgeProtocolError, match="stale or duplicate"):
                bridge.step([0.0] * 8)
        finally:
            server.stop()
    assert last["truncated"]
    messages = ["reset_request", *["step_request"] * 4]
    for message, raw in zip(messages, sent, strict=True):
        _assert_valid(message, _load(raw))
    for message, raw in zip([*["response"] * 4, "error_reply"], received, strict=True):
        _assert_valid(message, _load(raw))
    assert set(_load(received[0])["info"]) == set(DEFS["info"]["properties"])


def test_mock_crash_matches_schema() -> None:
    bridge = MockUnityBridge(max_steps=5000)
    response = bridge.reset(seed=1)
    while not response["terminated"]:
        assert not response["truncated"]
        response = bridge.step([0.0] * 8)
        _assert_valid("response", response)
    assert response["info"]["termination_reason"] == "crash"


def test_a_schema_change_needs_a_new_version_and_note() -> None:
    """The last row of the history in the docs describes the current schema."""
    text = (ROOT / "docs" / "BRIDGE_PROTOCOL.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| (\d+) \| `([0-9a-f]{12})` \| (.+) \|$", text, re.MULTILINE)
    assert [int(row[0]) for row in rows] == list(range(1, len(rows) + 1))
    version, observation_version, fingerprint, note = rows[-1]
    shape = json.dumps(_shape(SCHEMA), sort_keys=True, separators=(",", ":"))
    actual = hashlib.sha256(shape.encode("utf-8")).hexdigest()[:12]
    assert fingerprint == actual, (
        f"the schema changed: add a row to docs/BRIDGE_PROTOCOL.md with fingerprint {actual}"
    )
    assert SCHEMA["title"].endswith(f"version {version}")
    assert int(observation_version) == ENVIRONMENT["observation_version"]
    assert note.strip()

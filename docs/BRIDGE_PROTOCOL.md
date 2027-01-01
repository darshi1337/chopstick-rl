# Bridge protocol

Python and Unity exchange one UTF-8 JSON object per UDP datagram. The format is
published as a JSON Schema (draft 2020-12), so another bridge can be built and
checked without reading the Python or C# code:

- [`contracts/bridge_protocol.schema.json`](../contracts/bridge_protocol.schema.json)
  has the fields, types, required keys and bounds.
- [`contracts/bridge_protocol.examples.json`](../contracts/bridge_protocol.examples.json)
  has valid payloads, and malformed ones that the schema or the code refuses.
- [`contracts/environment.json`](../contracts/environment.json) explains what each
  observation and action channel means.

## Messages

| Schema definition | Direction | Purpose |
|---|---|---|
| `reset_request` | Python to Unity | Start an episode with a seed |
| `step_request` | Python to Unity | Advance one physics step |
| `response` | Unity to Python | Observation, reward, end flags and `info` |
| `error_reply` | Mock server to Python | Refuse a request |

Validate against one definition, such as `#/$defs/response`, when you know which
message to expect. The root of the schema accepts any of the four.

## Where the schema and the code differ

The schema describes what a correct sender writes. The receivers let some other
messages through, and the malformed examples mark them with
`"runtime_rejects": false`:

- Unknown fields are ignored.
- Unity clamps action values to their range. The mock uses them as they are. The
  Gymnasium environment refuses them before they are sent.
- Seeds outside 32 bits are not refused by Python, but C# stores a 32-bit `int`.
- `UnityBridge` and the environment do not check the bounds of `info` values, the
  list of termination reasons, or that `terminated` and `truncated` are never both
  true.

The Python receivers are stricter in one way. Write whole numbers without a
fraction or exponent: `1`, not `1.0`. JSON Schema treats both as integers, so a
message with `1.0` validates, but `UnityBridge` and the mock server refuse it. This
applies to `episode_id`, `step_index`, `seed` and `observation_version`. The malformed
examples mark these cases with `"schema_rejects": false`.

Unity never sends `error_reply`. It drops a malformed or stale request, and the
client raises `BridgeTimeoutError`. Python's `json` module accepts `NaN` and
`Infinity`, but they are not JSON, so refuse them while parsing.

## Changing the protocol

`python/tests/unit/test_bridge_protocol.py` runs in CI. It compares the schema
with `BridgeProtocol.cs`, `ChopstickBridge.cs`, `environment.json` and messages
recorded between `UnityBridge` and the mock server. It does not start the Unity
editor.

When a message changes:

1. Update the schema, `BridgeProtocol.cs`, the Python client and the mock together.
2. Raise the version in the schema title.
3. Add a row below. The test prints the new fingerprint, which covers everything
   in the schema except its descriptions.
4. If the meaning or order of the observation channels changes, raise
   `observation_version` too. Both sides check it in every response.

The schema version is not sent in the messages. Only `observation_version` is.

| Version | `observation_version` | Fingerprint | Compatibility |
|---|---|---|---|
| 1 | 2 | `fc51a8a860da` | First published schema. It describes the existing messages and changes none of them. |

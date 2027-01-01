"""Small UDP/JSON client for the Unity bridge.

The protocol is owned by this project (see docs/ARCHITECTURE.md) rather than
mlagents-envs, whose numpy pin conflicts with the PyTorch stack.
"""

from __future__ import annotations

import json
import math
import socket
from dataclasses import dataclass
from typing import Any

from chopstick_rl.environment.reset_options import RESET_OPTIONS_VERSION

OBSERVATION_SIZE = 36
ACTION_SIZE = 8
EXPECTED_OBSERVATION_VERSION = 2


@dataclass
class BridgeConfig:
    """Connection settings for one Unity worker."""

    host: str = "127.0.0.1"
    port: int = 55001
    timeout_seconds: float = 30.0
    max_datagram_bytes: int = 65535


class BridgeTimeoutError(RuntimeError):
    """Raised when Unity does not answer a request in time."""


class BridgeProtocolError(RuntimeError):
    """Raised when Unity returns a malformed response."""


class UnityBridge:
    """Request/response UDP client. One call equals one Unity physics step."""

    def __init__(self, config: BridgeConfig | None = None) -> None:
        self.config = config or BridgeConfig()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.settimeout(self.config.timeout_seconds)
        self.remote = (self.config.host, self.config.port)
        self.episode_id = 0
        self.step_index = 0

    def reset(self, seed: int, *, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Reset the Unity episode and return the first observation."""
        self.episode_id += 1
        self.step_index = 0
        return self.exchange(
            reset=True, seed=seed, action=[0.0] * ACTION_SIZE, reset_options=options
        )

    def step(
        self, action: list[float], *, arm_closed: bool | None = None
    ) -> dict[str, Any]:
        """Apply one rocket action and an optional explicit arm open/close command."""
        response = self.exchange(
            reset=False, seed=0, action=action, arm_closed=arm_closed
        )
        self.step_index += 1
        return response

    def _expected_step(self, *, reset: bool) -> int:
        """Return the step index Unity must report for this request."""
        return 0 if reset else self.step_index + 1

    def exchange(
        self,
        *,
        reset: bool,
        seed: int,
        action: list[float],
        arm_closed: bool | None = None,
        reset_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize a request, wait for a validated response."""
        if len(action) != ACTION_SIZE:
            raise ValueError(f"action must have {ACTION_SIZE} values, got {len(action)}")
        if arm_closed is not None and not isinstance(arm_closed, bool):
            raise TypeError("arm_closed must be a bool or None")
        payload = {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "action": [float(value) for value in action],
            "reset": bool(reset),
            "seed": int(seed),
        }
        if arm_closed is not None:
            payload["has_arm_command"] = True
            payload["arm_closed"] = arm_closed
        if reset_options:
            payload["reset_options"] = reset_options
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            self.socket.sendto(data, self.remote)
            raw, _ = self.socket.recvfrom(self.config.max_datagram_bytes)
        except (TimeoutError, ConnectionResetError) as exc:
            # Windows reports an ICMP port-unreachable as ConnectionResetError.
            raise BridgeTimeoutError(
                f"no Unity response from {self.remote} within "
                f"{self.config.timeout_seconds}s"
            ) from exc
        try:
            response = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BridgeProtocolError("Unity response is not valid JSON") from exc
        if isinstance(response, dict) and "error" in response:
            raise BridgeProtocolError(f"Unity rejected the request: {response['error']}")
        self._validate(
            response,
            expected_episode_id=self.episode_id,
            expected_step_index=self._expected_step(reset=reset),
        )
        # An older Unity build ignores unknown request fields, so require an echo.
        if reset_options and response.get("reset_options_version") != RESET_OPTIONS_VERSION:
            raise BridgeProtocolError(
                "Unity did not apply reset options. "
                "Pull the latest C# scripts and re-enter Play Mode."
            )
        return response

    @staticmethod
    def _validate(
        response: dict[str, Any],
        expected_episode_id: int | None = None,
        expected_step_index: int | None = None,
    ) -> None:
        """Fail loudly on truncated, stale or inconsistent packets."""
        required = ("episode_id", "step_index", "observation", "reward", "terminated", "truncated", "info")
        missing = [key for key in required if key not in response]
        if missing:
            raise BridgeProtocolError(f"Unity response missing keys: {missing}")
        if expected_episode_id is not None and response["episode_id"] != expected_episode_id:
            raise BridgeProtocolError(
                f"stale Unity response for episode {response['episode_id']}; "
                f"expected {expected_episode_id}"
            )
        if expected_step_index is not None and response["step_index"] != expected_step_index:
            raise BridgeProtocolError(
                f"Unity response step_index={response['step_index']}; "
                f"expected {expected_step_index} (one request must equal one step)"
            )
        observation = response["observation"]
        if not isinstance(observation, list) or len(observation) != OBSERVATION_SIZE:
            raise BridgeProtocolError(
                f"observation must contain {OBSERVATION_SIZE} floats, got "
                f"{len(observation) if isinstance(observation, list) else type(observation)}"
            )
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in observation):
            raise BridgeProtocolError("observation contains a non-finite value")
        if not isinstance(response["info"], dict):
            raise BridgeProtocolError("info must be an object")
        version = response["info"].get("observation_version")
        if version != EXPECTED_OBSERVATION_VERSION:
            raise BridgeProtocolError(
                f"Unity observation_version={version}; expected {EXPECTED_OBSERVATION_VERSION}. "
                "Pull the latest C# scripts and re-enter Play Mode."
            )

    def close(self) -> None:
        """Close the socket."""
        self.socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

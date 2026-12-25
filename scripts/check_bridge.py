#!/usr/bin/env python3
"""Check that a Python machine can reach a running Unity bridge.

Usage:
    python/.venv/Scripts/python.exe scripts/check_bridge.py \
        --host 192.168.1.25 --port 55001

With no --host, values from python/configs/base.yaml are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from chopstick_rl.environment.unity_bridge import (
    EXPECTED_OBSERVATION_VERSION,
    OBSERVATION_SIZE,
    BridgeConfig,
    BridgeProtocolError,
    BridgeTimeoutError,
    UnityBridge,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Send a reset plus live steps and report each response."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--config",
        default=None,
        help="YAML with environment.unity_host/port (defaults to local_remote.yaml if present)",
    )
    args = parser.parse_args()

    config_path = Path(args.config) if args.config else None
    if config_path is None:
        local = ROOT / "python" / "configs" / "local_remote.yaml"
        config_path = (
            local if local.is_file() else ROOT / "python" / "configs" / "base.yaml"
        )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    environment = config.get("environment", {})
    host = args.host or environment.get("unity_host", "127.0.0.1")
    port = args.port or int(environment.get("unity_port", 55001))

    try:
        with UnityBridge(BridgeConfig(host=host, port=port, timeout_seconds=args.timeout)) as bridge:
            response = bridge.reset(seed=args.seed)
            print(f"OK: {host}:{port} responded to reset")
            print(
                f"  episode_id={response['episode_id']} "
                f"step_index={response['step_index']} "
                f"observation_length={len(response['observation'])}"
            )
            version = response.get("info", {}).get("observation_version", "missing")
            print(f"  observation_version={version}")
            if len(response["observation"]) != OBSERVATION_SIZE or version != EXPECTED_OBSERVATION_VERSION:
                print(
                    "WARNING: Unity is running an older bridge build; "
                    "pull and recompile the C# scripts."
                )
            action = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            completed = 0
            for _ in range(int(args.steps)):
                response = bridge.step(action)
                completed += 1
                print(
                    f"  step {response['step_index']}: "
                    f"reward={response['reward']:.6f} "
                    f"terminated={response['terminated']} "
                    f"truncated={response['truncated']} "
                    f"reason={response['info'].get('termination_reason', '')!r}"
                )
                if response["terminated"] or response["truncated"]:
                    break
    except BridgeTimeoutError as exc:
        print(f"FAILED: {exc}")
        print("Check: Unity is in Play Mode, Training.unity is open, and UDP 55001 is allowed.")
        return 1
    except BridgeProtocolError as exc:
        print(f"FAILED: {exc}")
        print("Unity is running an older build; pull the latest C# scripts and re-enter Play Mode.")
        return 1

    print(f"OK: reset plus {completed} step request(s) completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

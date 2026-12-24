#!/usr/bin/env python3
"""Verify the Phase 1 CHOPSTICK foundation.

Run from the repository root with:

    python/.venv/Scripts/python.exe scripts/verify_setup.py

Checks Python version, required packages, repository layout and the Unity
manifest. It does not require the Unity Editor to be installed.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PACKAGES = (
    "numpy",
    "torch",
    "gymnasium",
    "yaml",
    "tensorboard",
    "matplotlib",
    "pandas",
    "pytest",
    "chopstick",
    "chopstick_rl",
)
REQUIRED_DIRS = (
    "unity/Chopstick/Assets/Models/Rocket",
    "unity/Chopstick/Assets/Models/Mechazilla",
    "unity/Chopstick/Assets/Scripts/Physics",
    "unity/Chopstick/Assets/Scripts/Control",
    "unity/Chopstick/Assets/Scripts/Catching",
    "unity/Chopstick/Assets/Scripts/Communication",
    "unity/Chopstick/Assets/Scenes",
    "blender/rocket",
    "blender/tower",
    "python/chopstick",
    "python/chopstick_rl/algorithms",
    "python/configs",
    "python/examples",
    "python/tests",
    "experiments/results",
    "docs",
)
REQUIRED_FILES = ("docs/API.md",)


def main() -> int:
    """Return 0 when every foundation check passes, 1 otherwise."""
    failures: list[str] = []
    print(f"OS:          {platform.platform()}")
    print(f"Python:      {sys.version.split()[0]} ({sys.executable})")

    if not (3, 11) <= sys.version_info[:2] <= (3, 12):
        failures.append("Python must be 3.11 or 3.12 for this project")

    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            failures.append(f"missing package {name}: {exc}")
            continue
        version = getattr(module, "__version__", "unknown")
        print(f"{name:<12} {version}")

    for relative in REQUIRED_DIRS:
        if not (ROOT / relative).is_dir():
            failures.append(f"missing directory: {relative}")
    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append(f"missing file: {relative}")

    try:
        import chopstick
        import gymnasium as gym
        from chopstick_rl.environment.unity_bridge import OBSERVATION_SIZE

        if chopstick.ENV_ID not in gym.envs.registry:
            failures.append("SuperHeavyCatch-v0 is not registered with Gymnasium")
        else:
            env = chopstick.make(chopstick.ENV_ID, use_unity=False)
            try:
                observation, info = env.reset(seed=0)
                if observation.shape != (OBSERVATION_SIZE,) or not isinstance(info, dict):
                    failures.append("public API returned an invalid reset result")
            finally:
                env.close()
    except Exception as exc:  # noqa: BLE001 - surface any API failure in the report
        failures.append(f"public API smoke check failed: {exc}")

    manifest = ROOT / "unity/Chopstick/Packages/manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data.get("dependencies"), dict):
            failures.append("Unity manifest has no dependencies object")
    except (OSError, ValueError) as exc:
        failures.append(f"invalid Unity manifest: {exc}")

    version_lines = (ROOT / "unity/Chopstick/ProjectSettings/ProjectVersion.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if not any(
        line.strip() == "m_EditorVersion: 6000.3.29f1" for line in version_lines
    ):
        failures.append("unexpected Unity target version")

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nAll Phase 1 foundation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

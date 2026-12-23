#!/usr/bin/env python3
"""Verify the generated CHOPSTICK assets without needing the Unity Editor.

The FBX files are re-imported in Blender headlessly to confirm that the named
articulated parts survived export. Textures are opened with Pillow.

Usage:
    python/.venv/Scripts/python.exe scripts/verify_assets.py [--blender PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "unity" / "Chopstick" / "Assets" / "Models"
TEXTURES = ROOT / "unity" / "Chopstick" / "Assets" / "Textures"
FBX_FILES = (
    MODELS / "Rocket" / "SuperHeavy.fbx",
    MODELS / "Mechazilla" / "Mechazilla.fbx",
    MODELS / "Environment" / "LaunchSite.fbx",
)
EXPECTED_TEXTURES = (
    "steel_albedo.png",
    "steel_normal.png",
    "steel_roughness.png",
    "engine_metal_albedo.png",
    "concrete_albedo.png",
    "concrete_normal.png",
    "concrete_roughness.png",
    "sky_equirect.png",
)


def find_blender(explicit: str | None) -> Path | None:
    """Locate a Blender executable from CLI, environment, cache or PATH."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("CHOPSTICK_BLENDER")
    if env:
        candidates.append(Path(env))
    temp = Path(os.environ.get("TEMP", "/tmp")) / "chopstick-tools"
    candidates.extend(
        sorted(temp.glob("blender-*/blender.exe"), reverse=True)
        if os.name == "nt"
        else sorted(temp.glob("blender-*/blender"))
    )
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def check_fbx(blender: Path) -> dict[str, list[str]]:
    """Re-import FBX files and return the object-name report."""
    command = [
        str(blender),
        "--background",
        "--python",
        str(ROOT / "blender" / "verify_fbx.py"),
        "--",
        *(str(path) for path in FBX_FILES),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = result.stdout
    start = output.index("ASSET_REPORT_BEGIN") + len("ASSET_REPORT_BEGIN")
    end = output.index("ASSET_REPORT_END")
    return json.loads(output[start:end].strip())


def assert_names(report: dict[str, list[str]], filename: str, needles: list[str], minimums: dict[str, int]) -> None:
    """Check that expected objects survived the FBX round trip."""
    names = report.get(filename)
    if names is None:
        raise AssertionError(f"no import report for {filename}")
    for needle in needles:
        if not any(needle in name for name in names):
            raise AssertionError(f"{filename}: missing object containing '{needle}'")
    for needle, count in minimums.items():
        actual = sum(1 for name in names if name.startswith(needle))
        if actual < count:
            raise AssertionError(f"{filename}: expected >= {count} '{needle}*' objects, found {actual}")
    print(f"[verify] {filename}: {len(names)} objects OK")


def check_textures() -> None:
    """Open every texture and verify it has non-zero dimensions."""
    for name in EXPECTED_TEXTURES:
        path = TEXTURES / name
        with Image.open(path) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                raise AssertionError(f"{name} has invalid dimensions")
        print(f"[verify] {name}: {width}x{height} OK")


def main() -> int:
    """Run all asset checks and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", help="path to a Blender executable")
    args = parser.parse_args()

    for path in FBX_FILES:
        if not path.is_file():
            print(f"[verify] MISSING {path}")
            return 1

    blender = find_blender(args.blender)
    if blender is None:
        print("[verify] Blender not found; pass --blender or set CHOPSTICK_BLENDER")
        return 1
    print(f"[verify] Blender: {blender}")

    report = check_fbx(blender)
    assert_names(
        report,
        "SuperHeavy.fbx",
        [
            "Rocket_Barrel",
            "Rocket_CatchPin_PosY",
            "Rocket_CatchPin_NegY",
            "Rocket_GridFin_0",
            "Rocket_GridFin_0_Pivot",
        ],
        {"Rocket_Engine_": 33, "Rocket_GridFin_": 4, "Rocket_GridFin_0_Pivot": 1},
    )
    assert_names(
        report,
        "Mechazilla.fbx",
        ["ChopstickArm_PosY_Pivot", "ChopstickArm_NegY_Pivot", "Tower_Crown"],
        {"Chopstick_Arm_": 10},
    )
    assert_names(
        report,
        "LaunchSite.fbx",
        [
            "Env_Ground",
            "Env_LaunchPad",
            "Env_WaterTank",
            "Env_BackgroundBuilding_A",
            "Env_BackgroundTree_00_Canopy",
        ],
        {
            "Env_TargetMarker_": 24,
            "Env_BackgroundBuilding_": 6,
            "Env_BackgroundTank_": 6,
            "Env_BackgroundTree_": 16,
        },
    )
    check_textures()
    print("[verify] all asset checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

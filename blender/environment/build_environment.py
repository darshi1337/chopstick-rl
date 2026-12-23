"""Build the launch facility around the tower.

Run with:
    blender --background --python blender/environment/build_environment.py

Produces:
    blender/environment/launch_site.blend
    unity/Chopstick/Assets/Models/Environment/LaunchSite.fbx

The skybox texture is generated separately by blender/textures/generate_textures.py
and is applied in Unity, not baked into this FBX.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bpy

from common import (
    UNITY_MODELS,
    box,
    clear_scene,
    cylinder,
    export_fbx,
    lathe,
    material,
    save_blend,
)


def build_ground(concrete, dirt) -> None:
    """Large ground plane and the octagonal launch pad slab."""
    box("Env_Ground", (900.0, 900.0, 1.0), (0, 0, -1.5), dirt)
    cylinder("Env_LaunchPad", 46.0, 2.0, (0, 0, 0.0), concrete, 8)

    for index in range(8):
        angle = 2.0 * math.pi * index / 8
        x = 42.0 * math.cos(angle)
        y = 42.0 * math.sin(angle)
        box(
            f"Env_PadBollard_{index:02d}",
            (1.2, 1.2, 2.2),
            (x, y, 2.1),
            concrete,
            (0.0, 0.0, angle),
        )

    # Flame trench cut-out suggestion: dark recessed channel beneath the pad.
    box("Env_FlameTrench", (10.0, 60.0, 1.6), (0, 0, 0.9), dirt)


def build_service_structures(steel, concrete, panel) -> None:
    """Winch building, water tower and propellant piping runs."""
    box("Env_WinchBuilding", (18.0, 12.0, 9.0), (-48.0, 16.0, 4.5), concrete)
    box("Env_WinchRoof", (19.0, 13.0, 0.5), (-48.0, 16.0, 9.25), steel)
    for index in range(6):
        box(
            f"Env_Window_{index:02d}",
            (2.0, 0.15, 1.4),
            (-54.0 + index * 2.6, 10.0, 5.5),
            panel,
        )

    for index in range(4):
        angle = 2.0 * math.pi * index / 4 + math.pi / 4
        x = 33.0 * math.cos(angle)
        y = 33.0 * math.sin(angle)
        cylinder(
            f"Env_WaterTankLeg_{index:02d}",
            0.45,
            16.0,
            (x + 60.0, y + 40.0, 8.0),
            steel,
            10,
        )
    cylinder("Env_WaterTank", 7.0, 9.0, (60.0, 40.0, 20.5), concrete, 24)

    for index in range(5):
        box(
            f"Env_PipeRun_{index:02d}",
            (0.7, 34.0, 0.7),
            (-34.0 + index * 2.2, -30.0, 0.9),
            steel,
        )


BACKGROUND_MIN_RADIUS = 180.0


def _check_background_location(x: float, y: float) -> None:
    """Keep new scenery outside the immediate launch and catch area."""
    if math.hypot(x, y) < BACKGROUND_MIN_RADIUS:
        raise ValueError("background scenery is too close to the launch pad")


def build_background_structures(steel, concrete, panel, tank) -> None:
    """Add distant assembly buildings and a small propellant tank farm."""
    buildings = (
        ("A", (42.0, 24.0, 16.0), (-210.0, 120.0, 8.0)),
        ("B", (30.0, 20.0, 11.0), (-155.0, 190.0, 5.5)),
        ("C", (52.0, 28.0, 18.0), (190.0, 150.0, 9.0)),
        ("D", (26.0, 20.0, 12.0), (245.0, 65.0, 6.0)),
        ("E", (36.0, 22.0, 12.0), (-230.0, -105.0, 6.0)),
        ("F", (42.0, 24.0, 15.0), (170.0, -180.0, 7.5)),
    )
    for suffix, size, location in buildings:
        _check_background_location(location[0], location[1])
        name = f"Env_BackgroundBuilding_{suffix}"
        box(name, size, location, concrete)
        box(
            f"{name}_Roof",
            (size[0] + 1.0, size[1] + 1.0, 0.6),
            (location[0], location[1], location[2] + size[2] / 2.0 + 0.3),
            steel,
        )
        box(
            f"{name}_Panel",
            (size[0] * 0.55, 0.2, 2.0),
            (
                location[0],
                location[1] - size[1] / 2.0 - 0.11,
                location[2] + 1.0,
            ),
            panel,
        )

    tank_positions = (
        (-170.0, -150.0),
        (-150.0, -170.0),
        (-130.0, -190.0),
        (150.0, 170.0),
        (170.0, 150.0),
        (190.0, 130.0),
    )
    for index, (x, y) in enumerate(tank_positions):
        _check_background_location(x, y)
        cylinder(
            f"Env_BackgroundTank_{index:02d}",
            5.0,
            12.0,
            (x, y, 6.0),
            tank,
            20,
        )


def build_coastal_scrub(trunk, foliage) -> None:
    """Add sparse, low coastal trees rather than a dense forest."""
    trees = (
        (-180.0, 80.0, 1.0),
        (-205.0, 105.0, 1.2),
        (-230.0, 75.0, 0.9),
        (-165.0, 145.0, 0.8),
        (-195.0, 165.0, 1.1),
        (165.0, 105.0, 1.0),
        (195.0, 135.0, 1.3),
        (225.0, 105.0, 0.9),
        (180.0, 185.0, 0.8),
        (215.0, 165.0, 1.0),
        (-180.0, -120.0, 1.1),
        (-215.0, -145.0, 0.8),
        (155.0, -175.0, 1.0),
        (190.0, -195.0, 1.2),
        (225.0, -165.0, 0.9),
        (250.0, 20.0, 1.0),
    )
    for index, (x, y, scale) in enumerate(trees):
        _check_background_location(x, y)
        cylinder(
            f"Env_BackgroundTree_{index:02d}_Trunk",
            0.28 * scale,
            2.4 * scale,
            (x, y, 1.2 * scale),
            trunk,
            8,
        )
        lathe(
            f"Env_BackgroundTree_{index:02d}_Canopy",
            [
                (0.9 * scale, 2.0 * scale),
                (1.6 * scale, 3.0 * scale),
                (1.8 * scale, 4.2 * scale),
                (1.1 * scale, 5.2 * scale),
                (0.0, 5.6 * scale),
            ],
            foliage,
            (x, y, 0.0),
            segments=8,
        )


def build_catch_target_marker(steel) -> None:
    """Visual reference ring marking the nominal catch centre on the pad."""
    for index in range(24):
        angle = 2.0 * math.pi * index / 24
        x = 18.0 + 4.6 * math.cos(angle)
        y = 4.6 * math.sin(angle)
        box(
            f"Env_TargetMarker_{index:02d}",
            (0.9, 0.25, 0.08),
            (x, y, 1.1),
            steel,
            (0.0, 0.0, angle),
        )


def main() -> None:
    """Build, save and export the launch environment."""
    clear_scene()
    concrete = material("M_Concrete", (0.44, 0.44, 0.42), 0.0, 0.85)
    dirt = material("M_GroundDirt", (0.24, 0.23, 0.20), 0.0, 0.95)
    steel = material("M_FacilitySteel", (0.40, 0.43, 0.46), 0.85, 0.48)
    panel = material("M_DarkPanel", (0.10, 0.12, 0.14), 0.25, 0.40)
    tank = material("M_TankWhite", (0.72, 0.74, 0.72), 0.25, 0.40)
    trunk = material("M_TreeTrunk", (0.20, 0.14, 0.08), 0.0, 0.90)
    foliage = material("M_CoastalFoliage", (0.12, 0.22, 0.10), 0.0, 0.95)

    build_ground(concrete, dirt)
    build_service_structures(steel, concrete, panel)
    build_background_structures(steel, concrete, panel, tank)
    build_coastal_scrub(trunk, foliage)
    build_catch_target_marker(steel)

    source = Path(__file__).parent / "launch_site.blend"
    destination = UNITY_MODELS / "Environment" / "LaunchSite.fbx"
    save_blend(source)
    export_fbx(destination)
    print(f"[environment] source: {source}")
    print(f"[environment] export: {destination}")
    print(f"[environment] objects: {len(bpy.data.objects)}")


if __name__ == "__main__":
    main()

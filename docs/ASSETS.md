# 3D assets and modelling pipeline (Phase 2)

## Provenance and licensing

All geometry, textures and the skybox are **generated procedurally from source
code in this repository** (seeded NumPy noise and parametric Blender Python).
No third-party models, textures or HDRIs were downloaded, so there are no
external asset licences to manage. Blender 4.5 LTS is used as a tool under the
GNU GPL; the generated assets are project outputs. Public Starbase aerial and
ground-level images were consulted only as visual references for the background
layout; no reference imagery is redistributed.

## Source files

| Source | Output |
|---|---|
| `blender/common.py` | Shared geometry, material and FBX helpers |
| `blender/rocket/build_rocket.py` | `blender/rocket/super_heavy.blend`, `Assets/Models/Rocket/SuperHeavy.fbx` |
| `blender/tower/build_tower.py` | `blender/tower/mechazilla.blend`, `Assets/Models/Mechazilla/Mechazilla.fbx` |
| `blender/environment/build_environment.py` | `blender/environment/launch_site.blend`, `Assets/Models/Environment/LaunchSite.fbx` |
| `blender/textures/generate_textures.py` | 8 PNGs in `Assets/Textures/` |

`blender/verify_fbx.py` re-imports each FBX to confirm named parts survived
export. Unity Editor scripts in `Assets/Scripts/Editor/` create materials and
assemble both scenes from the FBX files.

## Rebuild commands

```powershell
# From the repository root, with the Phase 1 environment active
python\.venv\Scripts\python.exe scripts\build_assets.py `
  --blender "$env:TEMP\chopstick-tools\blender-4.5.17-windows-x64\blender.exe"
```

On Fedora/fish, pass the path to your Blender binary instead. The script also
finds Blender via `CHOPSTICK_BLENDER` or `PATH`.

Verification alone:

```bash
python/.venv/bin/python scripts/verify_assets.py
```

## Model specifications

All dimensions are metres; Blender is Z-up and FBX is exported with
`axis_forward='-Z'`, `axis_up='Y'` for Unity (Y-up).

### Booster (`SuperHeavy.fbx`, 193 objects)

- 9 m diameter, ~70 m tall stainless-steel barrel with 20 ring seams and
  24 longitudinal stringers.
- 33 individual engine bells (3 centre + 10 inner ring + 20 outer ring) with
  gimbal rings.
- Four lattice grid fins, each parented to a hinge empty
  (`Rocket_GridFin_0..3_Pivot`) that Unity rotates about the radial axis.
- Two catch pins with flanges at local height 66 m, plus RCS thruster pods.
- Named moving parts: `Rocket_GridFin_0..3`, `Rocket_GridFin_0..3_Pivot`,
  `Rocket_CatchPin_PosY`, `Rocket_CatchPin_NegY`, `Rocket_Engine_00..32`.

### Mechazilla tower (`Mechazilla.fbx`, 251 objects)

- 146 m tower: four columns, horizontal rings at 12 m spacing, X-bracing,
  five service decks, crown and external elevator shaft.
- Two functional catch arms parented to pivot empties
  `ChopstickArm_PosY_Pivot` / `ChopstickArm_NegY_Pivot` at 74 m.
- Arm tips have C-shaped horns and dark contact pads. Unity rotates the pivot
  empties to open/close the arms in Phase 4.
- Arm geometry extends 18 m from each pivot toward the booster at x = 18 m.

### Launch site (`LaunchSite.fbx`, 109 objects)

- 900 m ground plane, octagonal launch pad, flame trench, bollards.
- Winch building, water tower, pipe runs, and 24 target markers.
- Six distant assembly buildings, a six-tank propellant farm, and sixteen sparse
  coastal trees/scrub. New scenery centres are at least 180 m from the pad;
  these objects are visual-only and do not add physics colliders.

### Textures

1024² steel albedo/normal/roughness, 512² engine metal albedo, 1024² concrete
albedo/normal/roughness, and a 2048×1024 equirectangular sky with procedural
clouds. All textures are seeded and deterministic.

## Using the project for RL training

Open `unity/Chopstick` in Unity 6000.3.29f1 and use the committed `Training.unity`
scene for data collection. Your external agent connects through the Python
bridge; it does not need to rebuild the Blender assets. See the
[README quickstart](../README.md#train-your-own-rl-agent) and
[Unity project guide](../unity/Chopstick/README.md).

## Unity setup steps (requires Unity 6000.3.29f1)

1. Open `unity/Chopstick` in Unity Hub (**Add > Add project from disk**).
2. Let Unity import the FBX and PNG files.
3. Menu **Chopstick > 1. Setup Materials** — configures importers and creates
   materials under `Assets/Materials/`.
4. Menu **Chopstick > 2. Build Training Scene** and **Build Visualization Scene**.
5. Verify in the Inspector that the rocket is ~70 m tall and the catch arms sit
   at 74 m. If FBX unit conversion scaled the model, set the ModelImporter scale
   factor to 1 and rebuild the scenes.

## Verification performed in Phase 2

- All three Blender scripts ran headlessly and exported FBX files.
- `scripts/verify_assets.py` re-imported each FBX and confirmed 189/251/109
  objects and the required named parts, and opened all eight PNGs with correct
  dimensions.
- Two NumPy broadcasting bugs in the texture generator were found and fixed
  during verification.

## Unity import verification

Unity 6000.3.29f1 imported all three FBX files and compiled the editor scripts.
Both training and visualization scenes build successfully. A read-only Unity
import check confirmed the new background objects and materials load correctly;
the committed scenes retain their existing two static colliders.

## Visualization and acceptance status

The current tree also includes exhaust-flame and telemetry scripts. These are
visualization features, not requirements of the RL observation/action contract.
A full manual catch acceptance run and a published multi-seed Unity benchmark
are still separate validation work; see [RESULTS.md](RESULTS.md).

# Unity project: Chopstick

This directory is the Unity 6 project for CHOPSTICK.

## Status

Opened, imported and compiled with Unity **6000.3.29f1**. The project builds both
scenes without compile errors, all imported models use the generated materials,
and a live play-mode UDP round-trip through `ChopstickBridge` passes. The
generated `Training.unity`, `Visualization.unity`, materials and config assets
are committed, so the project opens ready to play.

Rebuild the scenes at any time with the editor menu:

1. **Chopstick > 1. Setup Materials**
2. **Chopstick > 2. Build Training Scene**
3. **Chopstick > 2. Build Visualization Scene**

## Connect your own RL agent

Open `Training.unity` and enter **Play mode**. The `ChopstickBridge` listens on
UDP `55002` by default. From the repository root, install the Python environment
with `uv sync --project python`, then create the public environment with
`use_unity=True` and the matching host/port. Your agent can use any
Gymnasium-compatible learner; ML-Agents is not required.

See the [README quickstart](../../README.md#train-your-own-rl-agent) and
[environment contract](../../docs/ENVIRONMENT.md) for the observation, action,
reward, and optional `arm_closed` command.

## Target editor

- Unity **6000.3.29f1** (Unity 6.3 LTS), declared in `ProjectSettings/ProjectVersion.txt`.
- Install through Unity Hub, then use **Add > Add project from disk** and select
  this directory. Unity will generate the remaining `ProjectSettings` assets and
  `.meta` files on first open.

## Package manifest

`Packages/manifest.json` lists only built-in Unity modules needed for physics,
particle systems and testing. ML-Agents is intentionally not included: the
Python learning stack uses a custom UDP bridge (see `docs/ARCHITECTURE.md`).

## Intended asset layout

```
Assets/
├── Models/{Rocket,Mechazilla,Environment}/   # Blender imports (Phase 2)
├── Materials/  Textures/  Animations/  Particles/
├── Scripts/
│   ├── Physics/       # rigidbody, engine, gimbal, RCS, fuel, wind
│   ├── Control/       # abstract control interface + keyboard controller
│   ├── Environment/   # episode lifecycle, disturbances
│   ├── Catching/      # arms, hardpoints, catch validation
│   └── Communication/ # UDP bridge
└── Scenes/
    ├── Training.unity
    └── Visualization.unity
```

Do not add primitive-only placeholder models and call them finished assets.
Real modelling begins in Phase 2 with Blender source files under `blender/`.

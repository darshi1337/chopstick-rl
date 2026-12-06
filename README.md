# CHOPSTICK

**Teaching rockets how to come home.**

[![CI](https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml)
[![CodeQL](https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](python/pyproject.toml)

[Contributing](CONTRIBUTING.md) | [Development guide](docs/DEVELOPMENT.md) | [Code of Conduct](CODE_OF_CONDUCT.md) | [Security](SECURITY.md) | [Support](SUPPORT.md) | [License](LICENSE)

CHOPSTICK is a research project that simulates a SpaceX Super Heavy-class booster
returning to a Mechazilla-style launch tower, and uses that single shared
environment to implement, train, evaluate and compare seven reinforcement
learning algorithms.

> **Status: all seven phases implemented and the Unity project verified.** C#
> physics, control, catching and a UDP bridge; a tested Gymnasium environment;
> seven independent PyTorch algorithms; and a common training/experiment CLI with
> plots and a PID baseline. Unity 6000.3.29f1 compiles the project cleanly, both
> scenes build, and a live play-mode UDP round-trip passes. **No real Unity
> training results are claimed yet.** See [Project status](#project-status).

## Goals

- A detailed 3D booster and catch tower, modelled in Blender and rendered in Unity 6.
- A physically simulated, configurable rocket dynamics model in C# / Unity PhysX.
- A Gymnasium-style Python environment with a documented observation, action and
  reward contract, shared by every algorithm.
- **Independent PyTorch implementations** of DQN, REINFORCE, GRPO, TRPO, PPO,
  PETS and AlphaZero-inspired MCTS — not wrappers around Stable-Baselines3,
  CleanRL or the ML-Agents trainers.
- Reproducible, multi-seed experiments with a PID baseline and honest accounting
  of real environment steps versus model/search steps.

## Repository layout

```
chopstick-rl/
├── unity/Chopstick/          Unity 6 project skeleton (Assets/, Packages/, ProjectSettings/)
├── blender/                  Blender source files: rocket/, tower/, environment/
├── python/
│   ├── chopstick_rl/         Python package
│   │   ├── environment/      Gymnasium env + Unity bridge          (Phase 5)
│   │   ├── algorithms/       dqn, reinforce, grpo, trpo, ppo, pets, alphazero (Phase 6)
│   │   ├── networks/         shared PyTorch modules                (Phase 6)
│   │   ├── training/         common train CLI                      (Phase 6)
│   │   ├── evaluation/       comparison and metrics                (Phase 7)
│   │   ├── utilities/        seeding, config, logging
│   │   └── visualization/    TensorBoard / Matplotlib reporting    (Phase 7)
│   ├── configs/              YAML hyperparameters
│   └── tests/                unit + Unity communication integration tests
├── experiments/              configurations/ and results/
├── docs/                     ARCHITECTURE, PHYSICS, RL_ALGORITHMS, ENVIRONMENT, EXPERIMENTS
├── scripts/                  developer utilities
└── pyproject.toml (in python/)
```

## Prerequisites

| Tool | Required version | Notes |
|---|---|---|
| Unity Editor | 6000.3.29f1 (Unity 6.3 LTS) | Installed locally; install via Unity Hub elsewhere |
| Blender | 4.x or newer recommended | Installed locally (4.5.17 LTS); needed to rebuild assets |
| Python | 3.10.12 (project-local, managed by uv) | System Python is left untouched |
| uv | >= 0.4 | Already installed in this session |

ML-Agents 4.x officially supports Python 3.10.1-3.10.12. We provision Python
3.10.12 through uv rather than changing the system interpreter. The Python
bridge does **not** depend on `mlagents-envs`, because that package pins
`numpy<1.24` and conflicts with the PyTorch 2.8 / numpy 2.x algorithm stack.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#unity--python-bridge).

## Quick start

PowerShell (current session):

```powershell
# Install uv once (user site, does not change the system interpreter)
python -m pip install --user uv

# Provision the project interpreter and install locked dependencies
& "$env:APPDATA\Python\Python313\Scripts\uv.exe" python install 3.10.12
& "$env:APPDATA\Python\Python313\Scripts\uv.exe" sync --project python

# Verify the foundation
& python\.venv\Scripts\python.exe scripts\verify_setup.py
& python\.venv\Scripts\python.exe -m pytest python\tests -q
& python\.venv\Scripts\python.exe scripts\check_csharp_syntax.py
```

Fish shell (Fedora / Linux equivalent):

```fish
uv python install 3.10.12
uv sync --project python
python/.venv/bin/python scripts/verify_setup.py
python/.venv/bin/python -m pytest python/tests -q
```

Rebuild and verify the Phase 2 assets:

```powershell
& python\.venv\Scripts\python.exe scripts\build_assets.py `
  --blender "$env:TEMP\chopstick-tools\blender-4.5.17-windows-x64\blender.exe"
& python\.venv\Scripts\python.exe scripts\verify_assets.py
```

```fish
python/.venv/bin/python scripts/build_assets.py --blender /path/to/blender
python/.venv/bin/python scripts/verify_assets.py
```

In Unity 6, open `unity/Chopstick`, then run **Chopstick > 1. Setup Materials**
and **Chopstick > 2. Build Training Scene / Build Visualization Scene**.

Train an algorithm (from `python/`, with the project environment active):

```bash
python -m chopstick_rl.training.train --algorithm ppo --config configs/ppo.yaml
```

Add `--use-mock` for a smoke run without Unity, `--eval` for deterministic
evaluation, `--resume` to continue from a checkpoint, and `--seed` for repeats.

### Intel XPU / remote Unity

For an Intel GPU, create the XPU environment **outside OneDrive** (the repo venv
is inside OneDrive and can hit reparse-point lock errors):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_xpu_env.ps1
& "$env:USERPROFILE\chopstick-xpu-venv\Scripts\python.exe" -m chopstick_rl.training.train `
  --algorithm ppo --config configs/local_remote.yaml --device xpu `
  --episodes 100 --seed 42 --output-dir ../experiments/results/ppo_seed42
```

`configs/local_remote.yaml` sets `environment.unity_host` to the Unity laptop's
LAN IP (gitignored via `local*.yaml`). Verify the link first with
`scripts/check_bridge.py`. Never run `uv sync` on the XPU venv — it would restore
the CPU-only torch build.

## Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, tooling, docs | **Complete** |
| 2 | Blender rocket / tower / environment models | **Complete** (Unity import verified) |
| 3 | Rigid-body physics, engine, gimbal, RCS, manual control | **Implemented** (Unity compile + runtime smoke verified) |
| 4 | Catching arms, hardpoints, catch validation | **Implemented** (scene/runtime wiring verified) |
| 5 | Python environment + Unity bridge | **Complete** (live Unity round-trip verified) |
| 6 | Seven independent RL algorithms | **Implemented** (mock-validated) |
| 7 | Experiments, comparison, visualization | **Implemented** (no results claimed) |

Verified with Unity 6000.3.29f1: batch compile with no errors, both scenes built,
491 renderers with materials assigned, expected cameras and one audio listener
per scene, and a live play-mode UDP reset plus five-step round-trip through
`ChopstickBridge`. The full physics acceptance matrix (hover, fuel burn, manual
catch) is still listed in [docs/PHYSICS.md](docs/PHYSICS.md#validation-plan-phase-34).
The generated scenes, materials and ScriptableObject configs are committed, so
the project opens ready to play. No assets or training results have been
fabricated.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [3D assets and modelling pipeline](docs/ASSETS.md)
- [Physics model and assumptions](docs/PHYSICS.md)
- [RL algorithms: mathematical foundations](docs/RL_ALGORITHMS.md)
- [Environment contract](docs/ENVIRONMENT.md)
- [Experiments and comparison methodology](docs/EXPERIMENTS.md)
- [Development guide](docs/DEVELOPMENT.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Changelog](CHANGELOG.md)

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the
workflow, the local checks and the review bar. Start with a
[`good first issue`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or open a [Q&A discussion](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a)
for setup help. Report security issues through [SECURITY.md](SECURITY.md), not
in a public issue.

## License

CHOPSTICK is released under the [MIT License](LICENSE).

## Development rules

We keep physics and RL independent, pin hyperparameters in YAML, use type hints,
test what exists, and never present unverified results as working. Physics is an
approximation inspired by a Super Heavy-class booster, **not** a reproduction of
SpaceX's proprietary flight model.

## Contributors

Thanks to everyone who has contributed.

<!-- contributors:start -->
<p>
  <a href="https://github.com/darshi1337"><img src="https://github.com/darshi1337.png?size=100" width="50" alt="darshi1337" /></a>
</p>
<!-- contributors:end -->

<!-- automation smoke test -->

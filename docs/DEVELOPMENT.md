# Development Guide

This guide explains the repository layout, the test layers and the usual change
paths. Read [CONTRIBUTING.md](../CONTRIBUTING.md) first for the workflow.

## Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | 3.11 or 3.12 (CI: 3.12.14) | All Python work |
| uv | 0.4 or newer | Python environment and checks |
| Unity Editor | 6000.3.29f1 | C#, scenes and live bridge work |
| Blender | 4.x | Rebuilding FBX and texture assets |

Unity and Blender are optional. Most contributions only need Python.

A GPU is optional. The locked PyTorch build is CPU-only. Tests and mock training
run on a CPU. Real Unity training runs faster on a GPU.

## Local setup

Linux and macOS:

```bash
uv python install 3.12.14
uv sync --project python
python/.venv/bin/python scripts/verify_setup.py
```

Windows PowerShell:

```powershell
uv python install 3.12.14
uv sync --project python
& python\.venv\Scripts\python.exe scripts\verify_setup.py
```

The environment lives in `python/.venv` and is ignored by git. Python 3.12.14 is
pinned in `python/.python-version`.

## Repository map

| Path | Contents | Usual change |
|---|---|---|
| `python/chopstick_rl/environment/` | `ChopstickEnv`, UDP client, mock Unity server | Observation/action contract, bridge protocol |
| `python/chopstick_rl/algorithms/` | DQN, REINFORCE, GRPO, TRPO, PPO, PETS, AlphaZero | Algorithm loss, update rule, buffer |
| `python/chopstick_rl/networks/` | Shared MLP and policy modules | Network shape or distribution |
| `python/chopstick_rl/training/` | `train.py` CLI, config merge, checkpoints | CLI flags, logging, run artifacts |
| `python/chopstick_rl/evaluation/` | Metrics, seed comparison, PID baseline | Comparison method |
| `python/chopstick_rl/visualization/` | TensorBoard and Matplotlib output | Plots and reports |
| `python/chopstick_rl/utilities/` | Reference dynamics and catch validator | Equation checks |
| `python/configs/` | Base and per-algorithm YAML | Hyperparameters |
| `python/tests/` | Unit and mock integration tests | Repro tests for every fix |
| `unity/Chopstick/Assets/Scripts/Physics/` | Rigid body, engine, gimbal, RCS, fuel, wind | Dynamics |
| `unity/Chopstick/Assets/Scripts/Control/` | Control interface and manual keyboard input | Control mapping |
| `unity/Chopstick/Assets/Scripts/Environment/` | Episode lifecycle, resets, disturbances | Episode rules |
| `unity/Chopstick/Assets/Scripts/Catching/` | Arms, hardpoints, catch validation | Catch logic |
| `unity/Chopstick/Assets/Scripts/Communication/` | UDP bridge and message schema | Python/Unity protocol |
| `unity/Chopstick/Assets/Scripts/Editor/` | Scene, material and config builders | Generated Unity content |
| `blender/rocket/`, `blender/tower/`, `blender/environment/` | Procedural Blender sources | Model geometry |
| `scripts/` | Setup, asset, bridge and syntax checks | Developer tooling |
| `docs/` | Design and contract documents | Design changes |
| `experiments/configurations/` | Experiment manifests | Benchmark setup |

The generated Unity scenes, materials and `ScriptableObject` assets are
committed. `ChopstickSceneBuilder.cs` owns scene structure. If you change the
scene layout, change the builder and rebuild the scene.

## Test layers

1. **Unit tests** (`python/tests/unit/`) need no Unity and no network. They cover
   algorithms, metrics, reference dynamics, catch validation, config loading and
   committed assets.
2. **Mock integration tests** (`python/tests/integration/`) start a real UDP
   server on a free localhost port. The mock speaks the same protocol as
   `ChopstickBridge.cs`, so the socket path is real.
3. **Live Unity check** (`scripts/check_bridge.py`) needs Unity in Play mode. It
   sends a reset and five steps over UDP.
4. **Asset verification** (`scripts/verify_assets.py`) needs Blender. It
   re-imports each FBX and checks every texture.
5. **C# structural check** (`scripts/check_csharp_syntax.py`) is a fast brace and
   delimiter check. It is not a compiler. Open Unity for a real compile.

Run the fast checks from the repository root:

```bash
uv run --project python ruff check .
uv run --project python pytest python/tests -q
uv run --project python python scripts/check_csharp_syntax.py
uv run --project python python scripts/verify_setup.py
```

## Change paths

### Add or change an algorithm

1. Add or edit the package under `python/chopstick_rl/algorithms/<name>/`.
2. Import the agent in `python/chopstick_rl/training/train.py` and add it to
   `AGENTS`.
3. Add a config in `python/configs/<name>.yaml`. Layer it over `base.yaml`.
4. Add tests in `python/tests/unit/test_algorithms.py`.
5. Update `docs/RL_ALGORITHMS.md` with the objective and any new sample counter.

Keep each algorithm independent. Do not import Stable-Baselines3, CleanRL or an
ML-Agents trainer.

### Change the observation or action contract

This is a breaking change. Update all of these in one PR:

- `docs/ENVIRONMENT.md`
- `python/chopstick_rl/environment/chopstick_env.py`
- the C# observation/action builder under `unity/Chopstick/Assets/Scripts/`
- the mock server in `python/chopstick_rl/environment/mock_unity.py`
- the tests that assert the observation size and action mapping
- `info["observation_version"]`

### Change physics or catch rules

1. Change the C# component under `Scripts/Physics/` or `Scripts/Catching/`.
2. Update the Python reference model in
   `python/chopstick_rl/utilities/reference_dynamics.py` or
   `reference_catch.py` when the equation changes.
3. Add or update the equation tests.
4. Update `docs/PHYSICS.md` and run the Unity acceptance checks that apply.

Do not tune a constant in a scene when it belongs in `RocketPhysicsConfig`,
`CatchConfig` or `EpisodeConfig`.

### Change an asset

1. Edit the source under `blender/`.
2. Run `scripts/build_assets.py --blender /path/to/blender`.
3. Run `scripts/verify_assets.py`.
4. Commit the source change, the generated FBX/PNG files and the Unity `.meta`
   files together.

### Run an experiment

Put the manifest in `experiments/configurations/`. Write results under
`experiments/results/<name>/`, which git ignores. Record the config, seed,
Python version, Unity version and device in the run summary. Report real
environment steps separately from model and search steps.

Do not present a mock run as a Unity result. Mock runs are smoke tests.

## CI and local checks

CI runs the Python checks on Ubuntu with Python 3.12.14. It also runs CodeQL,
dependency review and a secret scan. It does not run Unity or Blender.

Run the Unity compile and the live bridge check locally when you touch C# or
scenes. Run the asset check locally when you touch Blender files. State in the
PR which local checks you ran and which you could not run.

## Repository automation

| Workflow | Trigger | What it does |
|---|---|---|
| `auto-merge.yml` | Dependabot PR | Enables squash auto-merge for patch and minor updates. Major updates need review. |
| `changelog-sync.yml` | Push to `main` | Rebuilds `[Unreleased]` from conventional commits since the last `v*` tag and opens a PR. |
| `contributors.yml` | Push to `main`, weekly | Rebuilds the README contributors wall and opens a PR when it changed. |
| `star-gate.yml` | PR opened or updated | Checks that the PR author starred the repository. Bot accounts are exempt. |

The two sync workflows need a `SYNC_TOKEN` secret: a fine-grained personal
access token with Contents and Pull requests write access. When the secret is
missing, the job posts a notice and skips instead of failing. Add it under
**Settings > Secrets and variables > Actions**.

Branch protection on `main` requires the CI jobs, CodeQL, the Gitleaks scan,
dependency review and the star gate before a PR can merge.

Public repositories must allow `pull_request_target` in an Actions event policy.
This repository has an active policy scoped to `labeler.yml`, `star-gate.yml`
and `welcome.yml`. Without it, those runs fail at startup with no jobs.

## Where to ask

Use [Q&A discussions](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a)
for setup questions. Use the issue templates for bugs and concrete feature
requests. Report vulnerabilities through [SECURITY.md](../SECURITY.md).

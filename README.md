<h1 align="center">CHOPSTICK</h1>

<p align="center">
  <img src="docs/assets/logo_banner_black.png" alt="Two crossed chopsticks" width="100%">
</p>

<p align="center"><strong>Teaching rockets how to come home.</strong></p>

<p align="center">
<a href="https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml"><img src="https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
<a href="https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml"><img src="https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml/badge.svg?branch=main" alt="CodeQL"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT%20No%20Claude-red.svg" alt="License: MIT No Claude"></a>
<a href="CONTRIBUTING.md"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"></a>
<a href="python/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg" alt="Python 3.11 | 3.12"></a>
</p>

<p align="center">
<a href="CONTRIBUTING.md">Contributing</a> |
<a href="docs/DEVELOPMENT.md">Development</a> |
<a href="CODE_OF_CONDUCT.md">Code of Conduct</a> |
<a href="SECURITY.md">Security</a> |
<a href="SUPPORT.md">Support</a> |
<a href="LICENSE">License</a>
</p>

<p align="center">
An open Unity 6 and Gymnasium environment for training your own RL agents to
catch a SpaceX Super Heavy-class booster with Mechazilla-style arms. Bring your
own algorithm, or use the included PyTorch reference learners.
</p>

<p align="center">
  <img src="docs/assets/unity_landing.gif" alt="Unity booster catch animation" width="320">
</p>

<p align="center">
  Last 15 seconds of a real Unity catch. The scripted hand controller pilots
  this clip. PPO starts from cloned demonstrations and then optimizes the live
  reward in Unity.
</p>

## Why CHOPSTICK

- **Bring your own agent.** Stable-Baselines3, CleanRL, a custom PyTorch policy
  or your own loop all work through the standard spaces and five-value `step`.
- **One shared environment.** Physics, rewards and catch rules live in Unity, so
  every learner faces the same task.
- **Seven reference learners.** DQN, PPO, TRPO, GRPO, REINFORCE, PETS and
  AlphaZero-inspired MCTS, each implemented independently in PyTorch.
- **No Unity required to start.** A reference dynamics model lets you test an
  agent before connecting the editor.
- **Reproducible experiments.** A common trainer, multi-seed runs, a PID
  baseline, metrics and comparison plots.

## Train your own RL agent

You do not need to modify the bundled learners. The public `chopstick` package
exposes standard Gymnasium spaces and the five-value `step()` API, so a custom
PyTorch policy, Stable-Baselines3, CleanRL, or your own training loop can use the
same environment.

### Quickstart

1. Install the locked Python environment from the repository root:

   ```bash
   uv sync --project python
   ```

2. Open `unity/Chopstick` in Unity **6000.3.29f1**, open `Training.unity`, and
   enter **Play mode**. The bridge listens on UDP `55002` by default. For a
   remote Unity machine, set `environment.unity_host` and
   `environment.unity_port` in your local config.

3. Connect your agent. This is an integration skeleton; replace `agent.act()` and
   `agent.update()` with your own policy and learner:

   <!-- docs-test: illustrative -->
   ```python
   import chopstick

   env = chopstick.make(
       "SuperHeavyCatch-v0",
       use_unity=True,
       config={
           "environment": {
               "unity_host": "127.0.0.1",
               "unity_port": 55002,
           }
       },
   )
   try:
       observation, info = env.reset(seed=42)
       for _ in range(1000):
           action = agent.act(observation)
           next_observation, reward, terminated, truncated, info = env.step(action)
           agent.update(
               observation, action, reward, next_observation,
               terminated, truncated, info,
           )
           observation = next_observation
           if terminated or truncated:
               observation, info = env.reset()
   finally:
       env.close()
   ```

Use `use_unity=False` only for fast mock smoke tests. It exercises the API and
training loop, but it is not the authoritative Unity physics backend. For
convenience, `chopstick.spaces`, `chopstick.rewards`, and `chopstick.wrappers`
provide space constructors, reward breakdown helpers, and Gymnasium wrappers
(such as `ClipContinuousAction` and `EpisodeMetricsWrapper`). See the
[API guide](docs/API.md), [environment contract](docs/ENVIRONMENT.md), and
[custom-agent example](python/examples/custom_agent.py) for the complete
contract.

## Environment at a glance

| Item | Value |
|---|---|
| Interface | Gymnasium 1.x: `reset`, `step`, `render`, `close` |
| Observation | 36 floats |
| Action | 8 continuous channels, or 6561 discrete grid actions |
| Simulation | Unity 6 / PhysX with a C# UDP bridge |
| Python | 3.11 or 3.12, with PyTorch reference agents included |

## Project layout

- `unity/Chopstick` — Unity 6 simulation, C# physics and bridge.
- `blender` — source models for the booster, tower and launch site.
- `python/chopstick` — public API facade.
- `python/chopstick_rl` — environment, bridge, networks, trainer and evaluation.
- `python/chopstick_rl/algorithms` — the seven reference learners.
- `python/configs` — YAML hyperparameters.
- `python/examples` — a random episode and a custom agent.
- `docs` — API, environment, physics, algorithm and experiment guides.
- `scripts` — setup, asset, bridge and syntax checks.

## Documentation

- **Train your own agent:** [quickstart](#train-your-own-rl-agent),
  [API guide](docs/API.md), [environment contract](docs/ENVIRONMENT.md), and
  [Python examples](python/examples/README.md).
- **Understand the design:** [architecture](docs/ARCHITECTURE.md),
  [physics](docs/PHYSICS.md), [RL algorithms](docs/RL_ALGORITHMS.md).
- **Run experiments:** [experiments guide](docs/EXPERIMENTS.md),
  [benchmark protocol](docs/BENCHMARK_PROTOCOL.md),
  [results and claims policy](docs/RESULTS.md),
  [results index](docs/results/index.yaml).
- **Build and maintain:** [development guide](docs/DEVELOPMENT.md),
  [3D assets](docs/ASSETS.md), [troubleshooting](docs/TROUBLESHOOTING.md),
  [releases and download verification](docs/RELEASES.md).
- **History:** [changelog](CHANGELOG.md).

## Project status

| Phase | Status |
|---|---|
| Foundation and tooling | Complete |
| Blender assets | Implemented; Unity re-import pending |
| Physics and manual control | Implemented; see the physics and Unity validation guides |
| Catching arms and validation | Implemented; colliders, dwell and fixed-joint latch verified |
| Python environment and bridge | Implemented; live 36-float round-trip and arm commands verified |
| External agent interface | Implemented; Gymnasium API and custom UDP bridge |
| Seven RL algorithms | Implemented; reference learners included |
| Experiments and comparison | Implemented; published Unity benchmarks tracked separately |

Short version:

- Python checks, mock training, all seven algorithm CLIs and the comparison
  pipeline pass.
- The Unity 6 project compiles and completes a live UDP reset plus steps,
  including explicit arm open/close commands.
- A scripted play-mode acceptance run validated arm travel, catch dwell and the
  fixed-joint latch.
- The full physics acceptance matrix (hover, fuel burn, manual catch) and a
  published multi-seed Unity benchmark are still pending.
- Mock runs are smoke tests, not benchmarks. No Unity training result is claimed;
  local Unity runs are not automatically published results. See the
  [results and claims policy](docs/RESULTS.md) and
  [results index](docs/results/index.yaml).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first, then
pick a
[`good first issue`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or ask in
[Q&A](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a).
Report security issues through [SECURITY.md](SECURITY.md), not in a public
issue.

## Ground rules

Physics and RL stay independent. Hyperparameters live in YAML. Every claim is
tested or clearly marked as pending. This is an approximation inspired by a
Super Heavy-class booster, not a reproduction of SpaceX's flight model.

## License

MIT with a No-Claude clause. See [LICENSE](LICENSE).

## Contributors

Thanks to everyone who has contributed.

<!-- contributors:start -->
<p>
  <a href="https://github.com/darshi1337"><img src="https://github.com/darshi1337.png?size=100" width="50" alt="darshi1337" /></a> <a href="https://github.com/AArohan950"><img src="https://github.com/AArohan950.png?size=100" width="50" alt="AArohan950" /></a> <a href="https://github.com/Ronitkapar"><img src="https://github.com/Ronitkapar.png?size=100" width="50" alt="Ronitkapar" /></a> <a href="https://github.com/raunaksahahere"><img src="https://github.com/raunaksahahere.png?size=100" width="50" alt="raunaksahahere" /></a> <a href="https://github.com/Abhyoday-001"><img src="https://github.com/Abhyoday-001.png?size=100" width="50" alt="Abhyoday-001" /></a> <a href="https://github.com/ghanenxra"><img src="https://github.com/ghanenxra.png?size=100" width="50" alt="ghanenxra" /></a> <a href="https://github.com/vaibhav-0x"><img src="https://github.com/vaibhav-0x.png?size=100" width="50" alt="vaibhav-0x" /></a> <a href="https://github.com/Rishankgupta08"><img src="https://github.com/Rishankgupta08.png?size=100" width="50" alt="Rishankgupta08" /></a> <a href="https://github.com/krishnapareekx"><img src="https://github.com/krishnapareekx.png?size=100" width="50" alt="krishnapareekx" /></a>
</p>
<!-- contributors:end -->

# Changelog

All notable changes to CHOPSTICK are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Document the external RL agent training workflow across the repository
  guides and refresh the GitHub About metadata.
- Add `FollowCamera.cs` to frame the booster in the Training scene and add the
  `docs/assets/unity_landing.gif` catch clip.
- Add a No-Claude clause to the MIT license.
- Add grid-fin aerodynamic control and 8-channel action space ([ac3af68](https://github.com/darshi1337/chopstick-rl/commit/ac3af68e3b0648b7dcf9d584898ba75d53de3fcb))
- Add public chopstick API and Gymnasium registration ([a97ca00](https://github.com/darshi1337/chopstick-rl/commit/a97ca00dee613b37ca09708d65d3f1862f3ca2ef))
- Complete training, evaluation and bridge audit ([da6c7e1](https://github.com/darshi1337/chopstick-rl/commit/da6c7e1ffdc23d8d4d7cc89073f22c1d004e11fb))
- Add collision-free multi-worker orchestration (#37) ([51ef66a](https://github.com/darshi1337/chopstick-rl/commit/51ef66aff364cb4eab469dbc912f0ae429c53989))
- Shape descent and alignment, and widen catch tolerances ([392ce5c](https://github.com/darshi1337/chopstick-rl/commit/392ce5ccfe230e21767a38cecf5a101ce9da1e79))
- Add scaled actions, warm-start checkpoint, and BC regularizer ([ac82c3f](https://github.com/darshi1337/chopstick-rl/commit/ac82c3feb0d7f696f63cad76f1e38d8196c77324))

### Fixed

- Make terminal and truncation flags mutually exclusive in Unity and the mock.
- Validate YAML config keys, types and common ranges with path-specific errors.
- Package public configs and warm-start checkpoints for clean wheel installs,
  and add clean-install checks to CI and releases.
- Add Gymnasium environment-checker coverage for continuous and discrete modes.
- Fix reward shaping, component scaling and catch tolerances in Unity, the
  Python mock and the docs.
- Fix PPO observation scaling, action scaling and gradient clipping.
- Check the repository stargazers in the star gate ([3a3e2c4](https://github.com/darshi1337/chopstick-rl/commit/3a3e2c44778780edeb0f5f6f7c55b150348214fd))
- Read stargazers with the sync token in the star gate ([0a00994](https://github.com/darshi1337/chopstick-rl/commit/0a00994e93e685912d411e929644a9f40606ec07))
- Resolve 3 pre-existing mypy errors in chopstick_rl (#51) (#52) ([dab1df3](https://github.com/darshi1337/chopstick-rl/commit/dab1df35ad817c9e8918cd8179904a735bd11f4e))
- Harden ChopstickEnv response validation (#50) ([2311b97](https://github.com/darshi1337/chopstick-rl/commit/2311b97d6bef6c2c5e4880cf2aeb0994e1a7c0fc))
- Frame booster, step physics manually, and move bridge port ([959661d](https://github.com/darshi1337/chopstick-rl/commit/959661d871411b5084ca7813e53da78c7008d023))
- Use repo-relative init_checkpoint path ([da7f963](https://github.com/darshi1337/chopstick-rl/commit/da7f9630b6f3d5e1cc427183041e332c4f90b31d))

### Security

- Support Python 3.11-3.12 and upgrade filelock and pillow (#6) ([fcd9632](https://github.com/darshi1337/chopstick-rl/commit/fcd9632ebf26bde9b3a73d118bf7788c8e3e3b9f))

## [0.1.0] - 2026-12-06

### Added

- Blender source models and generated FBX/texture assets for the Super
  Heavy-class booster, Mechazilla-style tower and launch site.
- Unity 6 project with rigid-body physics, engine, gimbal, RCS, fuel, wind,
  scripted catch arms, catch validation and two generated scenes.
- Gymnasium-style Python environment with a custom UDP bridge and a mock Unity
  server for tests without the editor.
- Independent PyTorch implementations of DQN, REINFORCE, GRPO, TRPO, PPO, PETS
  and AlphaZero-style MCTS.
- Common training, evaluation and plotting CLI with YAML configs, checkpoints,
  CSV summaries and TensorBoard output.
- PID baseline, comparison metrics, asset/build verification scripts and
  project documentation.

### Notes

- Mock training and live bridge smoke tests pass. No real Unity training
  results are claimed.
- The default PyTorch build is CPU-only. CUDA and Intel XPU are optional.

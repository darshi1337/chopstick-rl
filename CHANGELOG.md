# Changelog

All notable changes to CHOPSTICK are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add grid-fin aerodynamic control and 8-channel action space ([ac3af68](https://github.com/darshi1337/chopstick-rl/commit/ac3af68e3b0648b7dcf9d584898ba75d53de3fcb))
- Add public chopstick API and Gymnasium registration ([a97ca00](https://github.com/darshi1337/chopstick-rl/commit/a97ca00dee613b37ca09708d65d3f1862f3ca2ef))
- Complete training, evaluation and bridge audit ([da6c7e1](https://github.com/darshi1337/chopstick-rl/commit/da6c7e1ffdc23d8d4d7cc89073f22c1d004e11fb))
- Add collision-free multi-worker orchestration (#37) ([51ef66a](https://github.com/darshi1337/chopstick-rl/commit/51ef66aff364cb4eab469dbc912f0ae429c53989))
- Shape descent and alignment, and widen catch tolerances ([392ce5c](https://github.com/darshi1337/chopstick-rl/commit/392ce5ccfe230e21767a38cecf5a101ce9da1e79))
- Add scaled actions, warm-start checkpoint, and BC regularizer ([ac82c3f](https://github.com/darshi1337/chopstick-rl/commit/ac82c3feb0d7f696f63cad76f1e38d8196c77324))
- Add distant buildings and coastal scenery ([b1e9fc5](https://github.com/darshi1337/chopstick-rl/commit/b1e9fc534fc5495fc6a70be228027fb012a258e4))
- Add single-source environment contract and drift test (#13) ([d91d2d0](https://github.com/darshi1337/chopstick-rl/commit/d91d2d06f23b48e32cb02b4bef8e6aa62ad49754))
- Add chopstick.spaces, chopstick.rewards, and chopstick.wrappers ([792a09f](https://github.com/darshi1337/chopstick-rl/commit/792a09fa87a8bf3bb5ed6c3d54fa4832b6fd23dc))
- Add a reproducible hyperparameter sweep runner ([6e98161](https://github.com/darshi1337/chopstick-rl/commit/6e981619ac0a4b1afcf6857b83105d4837812efd))
- Add a machine-readable bridge protocol schema (#135) ([61096af](https://github.com/darshi1337/chopstick-rl/commit/61096af67b80c2dfc27e69c3b1f6255cdea38bfc))

### Fixed

- Check the repository stargazers in the star gate ([3a3e2c4](https://github.com/darshi1337/chopstick-rl/commit/3a3e2c44778780edeb0f5f6f7c55b150348214fd))
- Read stargazers with the sync token in the star gate ([0a00994](https://github.com/darshi1337/chopstick-rl/commit/0a00994e93e685912d411e929644a9f40606ec07))
- Resolve 3 pre-existing mypy errors in chopstick_rl (#51) (#52) ([dab1df3](https://github.com/darshi1337/chopstick-rl/commit/dab1df35ad817c9e8918cd8179904a735bd11f4e))
- Harden ChopstickEnv response validation (#50) ([2311b97](https://github.com/darshi1337/chopstick-rl/commit/2311b97d6bef6c2c5e4880cf2aeb0994e1a7c0fc))
- Frame booster, step physics manually, and move bridge port ([959661d](https://github.com/darshi1337/chopstick-rl/commit/959661d871411b5084ca7813e53da78c7008d023))
- Use repo-relative init_checkpoint path ([da7f963](https://github.com/darshi1337/chopstick-rl/commit/da7f9630b6f3d5e1cc427183041e332c4f90b31d))
- Align environment contracts and Gymnasium behavior ([1ce5f61](https://github.com/darshi1337/chopstick-rl/commit/1ce5f61de386f1d0f03109c98fb0588144f40694))
- Validate configs and verify wheel installs ([9006645](https://github.com/darshi1337/chopstick-rl/commit/9006645862854b82f6bdd71e2bc1e91f60e06f12))
- Harden Unity batchmode runner ([e09e6f3](https://github.com/darshi1337/chopstick-rl/commit/e09e6f38501ccf194bbcc4fb3982f423da1fa59f))
- Correct Unity test suite ([eeefa34](https://github.com/darshi1337/chopstick-rl/commit/eeefa340a6675fc1f84a2bda2cea5e5325b83772))
- Preserve wrapper action contracts ([95aacbb](https://github.com/darshi1337/chopstick-rl/commit/95aacbb5df5e97e0ac29e071275aa035906f355c))
- Handle missing XPU and relax checkpoint assertions ([7df2d12](https://github.com/darshi1337/chopstick-rl/commit/7df2d1231a67615dda2718f2817e1d29e50a118a))
- Harden bridge reset and numeric validation ([b5de772](https://github.com/darshi1337/chopstick-rl/commit/b5de7723dee1f4652053baf5e251010a24903e83))
- Reject boolean discrete actions and test the full grid ([97079e2](https://github.com/darshi1337/chopstick-rl/commit/97079e22d379336bb056824ffb9199c9cf27fcef))
- Keep the sweep going when a run raises or hangs ([f66c225](https://github.com/darshi1337/chopstick-rl/commit/f66c225769b6c7244e6ceda3221c6483724fe53a))

### Security

- Support Python 3.11-3.12 and upgrade filelock and pillow (#6) ([fcd9632](https://github.com/darshi1337/chopstick-rl/commit/fcd9632ebf26bde9b3a73d118bf7788c8e3e3b9f))
- Keep run artifacts inside the chosen directory ([84efb2c](https://github.com/darshi1337/chopstick-rl/commit/84efb2cf7bd3c6842513c2dfe2c9578986a67be5))
- Check parent paths, log dir collisions and event files ([677d354](https://github.com/darshi1337/chopstick-rl/commit/677d3544299a62858df76cc4a42e498055dd9458))
- Create TensorBoard event files exclusively ([7442b73](https://github.com/darshi1337/chopstick-rl/commit/7442b7380b68ddf12ba4ad7e0748ced2f71a0bf8))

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

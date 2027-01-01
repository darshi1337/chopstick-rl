# CHOPSTICK API

This document is the public API contract for the environment. It is aimed at
algorithm authors who should not need to know how the Unity simulation is
built. The environment does not import the bundled learners; any
Gymnasium-compatible agent can use it. The numerical observation/action layout
lives in [ENVIRONMENT.md](ENVIRONMENT.md); physics assumptions live in
[PHYSICS.md](PHYSICS.md).

> **Status.** The public facade, Gymnasium registration, reset/step contract,
> `get_observation()` and the rendering hook are implemented. The mock backend
> is covered by automated tests, and the live Unity bridge supports the current
> 36-float/eight-channel contract. Use `use_unity=True` for real training and
> `use_unity=False` only for smoke tests.
>
> Both continuous and discrete modes pass `gymnasium.utils.env_checker.check_env`
> with `skip_render_check=True`. When using `gymnasium.make`, run the checker on
> `env.unwrapped`; checking the wrapper stack itself emits Gymnasium's standard
> recommendation to use the raw environment.

## Install and import

```bash
uv sync --project python
python/.venv/bin/python -c "import chopstick; print(chopstick.__version__)"
```

```python
import chopstick
```

`chopstick` is the stable public package. The implementation remains in
`chopstick_rl`, which the reference algorithms, training CLI and tests import
directly. Standalone `python` blocks in this document run in CI against
`use_unity=False`; interface sketches are explicitly marked as illustrative.

## Train with your own agent

The bundled learners are optional references. Your agent only needs the public
spaces and `reset()`/`step()` methods; it does not need to import
`chopstick_rl.algorithms` or modify Unity.

For live Unity training, start `Training.unity` in Play mode and connect to its
bridge port (UDP `55002` by default):

<!-- docs-test: illustrative -->
```python
import chopstick

env = chopstick.make(
    "SuperHeavyCatch-v0",
    use_unity=True,
    config={"environment": {"unity_host": "127.0.0.1", "unity_port": 55002}},
)
observation, info = env.reset(seed=42)
action = agent.act(observation)  # your policy
next_observation, reward, terminated, truncated, info = env.step(action)
agent.update(observation, action, reward, next_observation, terminated, truncated, info)
env.close()
```

Use `use_unity=False` for a fast local smoke test. The mock mirrors the public
contract, but it is not a substitute for Unity physics or published benchmark
results. The [environment contract](ENVIRONMENT.md) documents every observation,
action, reward and termination field.

## Create an environment

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    while True:
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        if terminated or truncated:
            break
finally:
    env.close()
```

`use_unity=False` uses the in-process reference dynamics and catch validator.
It is intended for API tests and smoke runs. Reported training results must use
the Unity bridge (`use_unity=True`, the default).

Importing `chopstick` also registers the environment with Gymnasium:

```python
import gymnasium as gym
import chopstick  # registration side effect

env = gym.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    # gym.make returns the standard wrapper stack; use env.unwrapped for
    # get_observation() and other ChopstickEnv-specific methods.
    latest = env.unwrapped.get_observation()
finally:
    env.close()
```

### `make()` arguments

| Argument | Meaning |
|---|---|
| `env_id` | Registered id; currently `"SuperHeavyCatch-v0"`. |
| `config` | YAML-shaped dictionary, e.g. `{"environment": {"control_mode": "discrete"}}`. |
| `use_unity` | `True` (default) uses the UDP bridge; `False` uses the mock. |
| `bridge` | Optional pre-built bridge object for tests or custom transports. |
| `render_mode` | `None` (default) or `"human"`; see [Rendering](#rendering). |

## Environment interface

`chopstick.make()` returns a `chopstick.ChopstickEnv` directly, so its custom
methods are not hidden behind Gymnasium wrappers. Unity already truncates
episodes at its configured step limit. Illustrative interface summary (not
runnable as-is):

<!-- docs-test: illustrative -->
```python
class ChopstickEnv:
    action_space: gymnasium.spaces.Space
    observation_space: gymnasium.spaces.Box

    def reset(self, *, seed=None, options=None): ...
    def step(self, action): ...
    def get_observation(self): ...
    def render(self): ...
    def close(self): ...
```

### `reset(seed=None, options=None)`

Returns `(observation, info)`. The optional `seed` is forwarded to Unity's
disturbance RNG and makes initial conditions reproducible.

`options` overrides the scenario for one episode. Omitting it, or passing `{}`,
keeps the default behaviour. A non-empty mapping needs `"version": 1`; every
other key is optional:

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(
        seed=42,
        options={
            "version": 1,
            "preset": "hard",
            "initial_state": {"fuel_fraction": 0.5},
            "wind": {"max_speed": 6.0},
        },
    )
finally:
    env.close()
```

| Key | Value |
|---|---|
| `version` | `1` |
| `seed` | Integer in `[0, 2147483647]`; must match `seed=` if both are given. |
| `preset` | `easy`, `nominal` or `hard`. Explicit fields below override it. |
| `initial_state.position` | `[x, y, z]` in metres; `x`, `z` in `[-500, 500]`, `y` in `[10, 2000]`. |
| `initial_state.velocity` | `[x, y, z]` in m/s, each in `[-150, 150]`. |
| `initial_state.tilt_degrees` | `[0, 45]`, about the configured tilt axis (world Z). |
| `initial_state.fuel_fraction` | `[0, 1]` of the full propellant load. |
| `wind.max_speed` | `[0, 50]` m/s. Observations 30-32 are still divided by 12 m/s. |
| `wind.gust_rate` | `[0, 1]`; the default is `0.08`. |

| Preset | Position | Tilt | Wind `max_speed` |
|---|---|---|---|
| `easy` | `[18, 300, 0]` | 0 | 0 |
| `nominal` | backend default | backend default | backend default |
| `hard` | `[30, 600, 10]` | 8 | 18 |

The presets are starting points and have not been calibrated against agent
success rates. The mock has no tilt and no wind by default, while Unity starts
with a 4 degree tilt and 12 m/s wind. The mock applies wind only when `wind`
settings are present, with its own gust model, and still adds its seeded 0.1 m
position noise to a requested position.

An unknown key or invalid value raises `ValueError` that starts with the field
path, for example `options.wind.max_speed: expected a number in [0, 50]`.

### `step(action, arm_closed=None)`

Returns the Gymnasium five-tuple (illustrative unpacking). The optional
`arm_closed` boolean commands the catch arms for one physics step; omit it for
proximity-based automatic arm control:

<!-- docs-test: illustrative -->
```python
observation, reward, terminated, truncated, info
```

- Continuous mode accepts a `Box(8,)` float action. Non-finite values and
  out-of-range channels raise `ValueError` before a packet is sent.
- Discrete mode accepts an integer in `[0, 6561)` and decodes it to the same
  eight physical controls; a non-integer index raises `TypeError`.
- Invalid shapes raise `ValueError` before a packet is sent.
- `terminated` means the catch/crash/unsafe-contact rules fired.
- `truncated` means the episode reached its configured step limit.
- `info` contains the reward breakdown, catch diagnostics and
  `observation_version`.

### Response validation

`ChopstickEnv` validates every bridge response before returning it or updating
`get_observation()`, raising `chopstick.EnvironmentProtocolError` (also exported
from `chopstick_rl.environment`, subclass of `RuntimeError` with `.field`,
`.expected`, and `.value` attributes) on malformed responses:

- `reset()` validates that the response is a mapping, `observation` is a 1-D
  numeric (non-boolean) vector of shape `(36,)` with all finite values inside
  `[-100.0, 100.0]`, and `info` is a mapping containing all 16 required keys
  with valid types and finite numeric values.
- `step()` enforces all `reset()` checks plus finite real `reward` (not `bool`)
  and strict boolean `terminated` and `truncated`.
- Out-of-range observations are **rejected**, never silently clipped, so scale
  mismatches or numerical blowups fail loudly instead of corrupting training.

### `get_observation()`

Returns a copy of the most recent observation without stepping or sending a
packet. It raises `RuntimeError` before the first `reset()`. This is useful for
logging and for planners that need the current state between decisions.

### `close()`

Closes the UDP socket when the environment owns one. It is safe to call from a
`finally` block. The mock bridge needs no resources.

## Spaces

### Observation

The current observation is a `Box(low=-100.0, high=100.0, shape=(36,), dtype=float32)`
vector. It is numerical, not
pixel-based: position, velocity, orientation, angular velocity, fuel, target,
relative state, arm state, wind, grid-fin state and dynamic pressure. See
[ENVIRONMENT.md](ENVIRONMENT.md#observation-space) for the exact order,
normalisation and sanity-range rationale. Out-of-range or non-finite values
raise `EnvironmentProtocolError` rather than being clipped.

The observation builder is fixed for API version 2. A future phase will add
configurable observation functions and camera observations; this document will
be updated when those exist.

### Action

Continuous mode (illustrative space definition):

<!-- docs-test: illustrative -->
```python
Box(low=[0, -1, -1, -1, -1, -1, -1, -1],
    high=[1, 1, 1, 1, 1, 1, 1, 1],
    shape=(8,), dtype=float32)
```

The eight channels are throttle, gimbal X/Z, RCS pitch/yaw/roll, grid-fin pitch
pair and grid-fin yaw pair. Discrete mode uses `Discrete(6561)` (`3^8`): throttle
is quantised to 0/0.5/1 and every other channel to -1/0/+1. The discrete grid is
a convenience for DQN/AlphaZero-style experiments, not a claim that three levels
are sufficient for high-performance control.

For custom controllers, `env.step(action, arm_closed=True)` or
`env.step(action, arm_closed=False)` additionally commands the catch arms for one
physics step. Omitting `arm_closed` preserves proximity-based automatic control;
the rocket action and observation schemas do not change.

```python
import chopstick

env = chopstick.make(
    "SuperHeavyCatch-v0",
    use_unity=False,
    config={"environment": {"control_mode": "discrete"}},
)
try:
    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(0)
finally:
    env.close()
```

## `info` diagnostics

Every response includes an `info` mapping. The current keys are:

| Key | Meaning |
|---|---|
| `observation_version` | Schema version; must be `2` for the 36-float contract. |
| `catch_success` | `CatchValidator` accepted the catch. |
| `position_error`, `relative_velocity`, `orientation_error` | Catch/terminal diagnostics. |
| `fuel_used` | Propellant consumed in the episode. |
| `termination_reason` | `catch_validated`, `unsafe_tower_contact`, `crash`, `timeout`, or empty. |
| `reward_progress`, `reward_alignment`, `reward_orientation`, `reward_velocity`, `reward_angular`, `reward_fuel`, `reward_time`, `reward_terminal` | Eight required reward components. |
| `reward_descent`, `reward_lateral_velocity`, `reward_action` | Extra reward components. All 11 components sum to the step reward; `reward_descent` and `reward_lateral_velocity` are nonzero in Unity and the mock. |
| `episode_reward` | Cumulative reward for the current episode. |

Algorithms must not parse Unity internals. Everything public travels through
this mapping and the observation vector.

Unity has already applied `EpisodeConfig.rewardScale` to the returned reward and
its components. If your learner applies an additional reward scale, account for
that explicitly so the update signal is not scaled twice.

## Rendering

The Unity application window is the renderer. Python does not receive RGB
frames in this version, so `render_mode` supports only `None` and `"human"`.

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False, render_mode="human")
try:
    env.render()  # compatibility hook; returns None
finally:
    env.close()
```

Omit `use_unity=False` when connecting to a live Unity window.

Requesting `"rgb_array"` raises `ValueError`. Do not interpret `render()` as a
promise that frames are available to Python. For visual inspection, run Unity
with `Visualization.unity` and drive it through the bridge. A Python-side
visualisation launcher is a later phase.

## Reproducibility

- `reset(seed=...)` seeds the Unity disturbance RNG; the bridge also tags each
  episode.
- The physics timestep is fixed at 0.01 s in the Unity configuration.
- Every training run records the seed, configuration and environment version.
- The mock bridge is deterministic for a fixed seed and is for tests/smoke runs,
  not reported benchmark results.

## Custom algorithms

A custom agent only needs the standard spaces and the five-value `step()`:

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
observation, info = env.reset(seed=0)

for step in range(100):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

A minimal trainable interface is shown in
[`python/examples/custom_agent.py`](../python/examples/custom_agent.py). The
reference agents use a richer internal interface because their update rules
differ; the environment never imports an agent.

## Convenience modules

Three public convenience modules are available under `chopstick` for external
agents without importing `chopstick_rl` internals:

- `chopstick.spaces` — constructors for the 36-float observation space
  (`make_observation_space()`), continuous/discrete action spaces
  (`make_action_space()`), and discrete action decoding
  (`decode_discrete_action()`).
- `chopstick.rewards` — documented reward component keys
  (`REQUIRED_REWARD_KEYS`, `EXTRA_REWARD_KEYS`, `ALL_REWARD_KEYS`) and helpers
  (`extract_reward_breakdown()`, `sum_reward_components()`,
  `compute_weighted_reward()`).
- `chopstick.wrappers` — Gymnasium wrappers tailored to the CHOPSTICK contract:
  `ClipContinuousAction`, `WeightedRewardWrapper`, and `EpisodeMetricsWrapper`.

```python
import chopstick
from chopstick.rewards import extract_reward_breakdown
from chopstick.spaces import make_action_space, make_observation_space
from chopstick.wrappers import ClipContinuousAction, EpisodeMetricsWrapper

obs_space = make_observation_space()
act_space = make_action_space("continuous")
env = EpisodeMetricsWrapper(
    ClipContinuousAction(chopstick.make("SuperHeavyCatch-v0", use_unity=False))
)
try:
    observation, info = env.reset(seed=0)
    assert obs_space.contains(observation)
    observation, reward, terminated, truncated, info = env.step(
        act_space.sample()
    )
    breakdown = extract_reward_breakdown(info)
    assert len(breakdown) >= 8
finally:
    env.close()
```

### Ownership, versioning, and deprecation

- **Ownership:** `chopstick.spaces`, `chopstick.rewards`, and
  `chopstick.wrappers` are owned by the public `chopstick` facade and versioned
  alongside `chopstick.__version__`.
- **API versioning:** Each module exposes `API_VERSION` (currently `2`, matching
  `info["observation_version"]` for the 36-float contract).
- **Compatibility and deprecation:** Existing exports, signatures, space
  geometries, and reward keys are frozen within `API_VERSION = 2`. Additive
  helpers may be added in minor releases. Breaking changes, renames, or
  removals will emit a `DeprecationWarning` for at least one minor release and
  increment `API_VERSION`.

## Mock vs Unity

| Mode | Physics | Use |
|---|---|---|
| `use_unity=False` | Python reference dynamics | Fast API tests, smoke runs, CI |
| `use_unity=True` | Unity PhysX + C# components | Authoritative training/evaluation |

The mock mirrors the observation/action/reward contract, not every Unity
collision detail. Never present mock numbers as benchmark results.

## Known limitations

- No RGB frames or Python camera feed; rendering is owned by the Unity window.
- Observation layout is fixed; configurable observation functions are later work.
- The mock backend does not reproduce every Unity collision detail.
- Published multi-seed Unity benchmark results are tracked separately in
  [RESULTS.md](RESULTS.md); mock runs are smoke tests only.

## Related documents

- [Environment contract](ENVIRONMENT.md)
- [Architecture](ARCHITECTURE.md)
- [Physics assumptions](PHYSICS.md)
- [Experiments](EXPERIMENTS.md)
- [Development guide](DEVELOPMENT.md)

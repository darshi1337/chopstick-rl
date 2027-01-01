# Environment contract

The environment contract was specified in Phase 1 and is implemented in Phase 5.
The machine-readable source of truth lives in
[`contracts/environment.json`](../contracts/environment.json) and is checked
against Python and C# sources by
`python/tests/unit/test_environment_contract.py`. The messages that carry it are
described in [BRIDGE_PROTOCOL.md](BRIDGE_PROTOCOL.md).
Every algorithm uses this exact contract; differences in action granularity are
documented in [RL_ALGORITHMS.md](RL_ALGORITHMS.md#2-action-space-differences).
The public entry point and custom-agent guide are in [API.md](API.md).

## Using the environment with your own agent

Create the environment with `use_unity=True` for real training and connect to
the Unity editor running `Training.unity` in Play mode. The default bridge is
UDP `127.0.0.1:55002`; override `environment.unity_host` or
`environment.unity_port` for a remote editor. Use `use_unity=False` only for
fast mock smoke tests.

Your agent receives a 36-float observation and returns either eight continuous
controls or one discrete grid index. It can also pass `arm_closed=True` or
`False` to `step()` for explicit arm control. No bundled algorithm is required.

## Gymnasium-style API

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(
        env.action_space.sample()
    )
finally:
    env.close()
```

`gymnasium.make("SuperHeavyCatch-v0", use_unity=False)` also works after
importing `chopstick`. Illustrative interface summary (not runnable as-is):

<!-- docs-test: illustrative -->
```python
class ChopstickEnv(gym.Env):
    observation_space: spaces.Box      # normalized float32 vector
    action_space: spaces.Box | spaces.Discrete
    def reset(self, *, seed=None, options=None) -> tuple[Obs, dict]
    def step(self, action) -> tuple[Obs, float, bool, bool, dict]
    def get_observation(self) -> Obs
    def render(self) -> None
    def close(self) -> None
```

`reset(seed=...)` must produce reproducible initial conditions in both Python
and Unity. `info` contains diagnostics and the reward breakdown; it is required,
not optional, because the comparison plots read from it. `get_observation()`
returns a copy of the latest observation without stepping, and `render()` is a
compatibility hook because human rendering belongs to the Unity window. Only an
empty `options` mapping is currently accepted; unknown per-episode overrides fail
loudly.

### Deterministic reset and seed contract

- **Unity (`ChopstickBridge.DoReset`):** Calls `UnityEngine.Random.InitState(seed)`
  and `wind.SetSeed(seed)`, resets `episodeSteps = 0`, clears `terminalApplied`,
  assigns `episodeId = requestEpisodeId`, and resets simulation, rewards, and
  actions.
- **Mock (`MockUnityBridge._apply_reset`):** Uses a fresh local
  `np.random.default_rng(seed)` to perturb the initial booster position around
  `[18.0, 500.0, 0.0]` (`normal(0, 0.1, 3)`), increments `episode_id`, resets
  `step_index` and `steps` to `0`, clears `terminal_applied`, resets arm
  mechanism state, and zeroes `episode_reward` and `terminal_reward`.
- **Intentional differences:** The mock does not simulate a wind field (wind
  channels `30-32` are `0.0`) and uses NumPy's PRNG rather than Unity's RNG, so
  observations match *within the same implementation* for the same seed, not
  numerically between mock and Unity.
- **Episode and step counters:** Every `reset()` increments `episode_id` and
  reports `step_index == 0`; the next `step()` reports `step_index == 1`.
  Cross-machine bit-exact physics is not guaranteed across different CPUs,
  compilers, or Unity versions; compare runs on the same platform and build.
- **Verification:** `python/tests/integration/test_deterministic_reset.py`
  exercises same-seed equality, different-seed inequality, fresh-vs-reused
  environments, post-termination resets, and UDP bridge counter semantics.

## Observation space

All values are normalized to roughly $[-1,1]$; scale constants live in a YAML
config and are shared by every algorithm. The vector order is fixed.

| # | Observation | Description | Normalization |
|---|---|---|---|
| 0-2 | Rocket position | World-frame position, $(x,y,z)$ | divide by configured position scale |
| 3-5 | Linear velocity | World-frame velocity, $(v_x,v_y,v_z)$ | divide by velocity scale |
| 6-9 | Orientation | Quaternion $(x,y,z,w)$, normalized | unit norm |
| 10-12 | Angular velocity | $(\omega_x,\omega_y,\omega_z)$ | divide by angular scale |
| 13 | Fuel remaining | $m_p / m_{p,0}$ | $[0,1]$ |
| 14-16 | Target position | Catching region $(x,y,z)$ | divide by position scale |
| 17-19 | Relative position | $p_{\text{rocket}} - p_{\text{target}}$ | divide by position scale |
| 20-22 | Linear velocity (duplicate) | The same world-frame velocity as indices 3-5 | divide by velocity scale |
| 23-26 | Target orientation | Desired quaternion | unit norm |
| 27-29 | Arm state | Positive/negative normalized arm angles and positive-arm engagement flag | normalized by the configured arm limits |
| 30-32 | Wind | Wind vector | divide by max wind speed |
| 33 | Grid-fin pitch pair | Normalized deflection of the $\pm X$ pair | $[-1,1]$ |
| 34 | Grid-fin yaw pair | Normalized deflection of the $\pm Z$ pair | $[-1,1]$ |
| 35 | Dynamic pressure | $q=\tfrac12\rho\lVert v_{\text{rel}}\rVert^2$ | divide by `dynamicPressureScale` |

Any change to this ordering is a breaking change and requires a version bump in
`info["observation_version"]`. Current version: **2** (36 floats; version 1 was
the original 33-float vector without grid-fin state).

### Response validation and sanity bounds

`ChopstickEnv.observation_space` is `Box(low=-100.0, high=100.0, shape=(36,), dtype=float32)`.
Nominal trajectories stay near $[-1, 5]$, while legitimate exploratory maneuvers
(such as sustained full-throttle climbs or high-speed horizontal flight) can
exceed $10.0$ in normalized position or dynamic pressure. The $[-100.0, 100.0]$
sanity range accommodates those physical trajectories while still catching
unnormalized units (e.g. raw metres, fuel mass, or unscaled dynamic pressure)
and numerical blowups.

**Reject rather than clip.** `ChopstickEnv` validates every bridge response on
both `reset()` and `step()` and raises `EnvironmentProtocolError` (carrying
`.field`, `.expected`, and `.value`) on any contract violation rather than
silently clipping out-of-range observations. Silent clipping would hide broken
normalization scales, diverging physics, or corrupted packets and quietly poison
learner updates. Specifically:

- `observation` must be a 1-D numeric (non-boolean) sequence or `ndarray` of
  shape `(36,)`, all values finite and within `[-100.0, 100.0]`.
- On `step()`, `reward` must be a finite real number (not `bool`), and
  `terminated` and `truncated` must be strict booleans.
- On both `reset()` and `step()`, `info` must be a mapping containing all 16
  documented keys (`observation_version == 2`, boolean `catch_success`, string
  `termination_reason`, and finite real values for `position_error`,
  `relative_velocity`, `orientation_error`, `fuel_used`, the eight required
  reward components, and `episode_reward`). Three extra reward components
  (`reward_descent`, `reward_lateral_velocity`, `reward_action`) complete the
  Unity breakdown. Extra keys are preserved.
- Failed validation never overwrites `get_observation()`.

## Action space

Continuous (`spaces.Box`, shape `(8,)`):

| Index | Control | Range |
|---|---|---|
| 0 | Main engine throttle | $[0,1]$ |
| 1 | Gimbal X | $[-1,1]$ |
| 2 | Gimbal Z | $[-1,1]$ |
| 3 | RCS pitch (about body X) | $[-1,1]$ |
| 4 | RCS yaw (about body Z) | $[-1,1]$ |
| 5 | RCS roll (about body Y) | $[-1,1]$ |
| 6 | Grid-fin pitch pair (fins on $\pm X$) | $[-1,1]$ |
| 7 | Grid-fin yaw pair (fins on $\pm Z$) | $[-1,1]$ |

Discrete algorithms use the 6561-action quantized grid defined in
[RL_ALGORITHMS.md](RL_ALGORITHMS.md#2-action-space-differences). Unity receives
the eight physical control values in both cases. Continuous actions with a
non-finite value or a channel outside its documented range are rejected before
a packet is sent; discrete actions must be integer indices in `[0, 6561)`.

The catch arms have an optional auxiliary command, separate from those eight
channels. Pass `arm_closed=True` or `False` to `env.step(action, arm_closed=...)`
(or `UnityBridge.step`) to explicitly close or open them for that physics step.
Omit it to use proximity-based automatic control. This lets a custom RL controller
operate the arms without invalidating existing eight-channel policies or
checkpoints:

<!-- docs-test: illustrative -->
```python
observation, reward, terminated, truncated, info = env.step(action, arm_closed=True)
```

Keyboard manual control maps directly onto the same eight rocket controls so that
a human can test episodes and perform a catch without any RL agent. Mapping:
W/S throttle, A/D gimbal X, Q/E gimbal Z, I/K RCS pitch, J/L RCS yaw,
U/O RCS roll, Z/C grid-fin pitch, V/B grid-fin yaw. **N** closes the arms and
**M** opens them. `ChopstickSimulation` attaches this controller by default; the
bridge replaces the rocket control source through `SetControlSource(IControlSource)`.

## Reward function (implemented in Unity and mirrored by the mock)

Let $d_t=\lVert \mathbf p_t-\mathbf p_{\text{target}}\rVert$ be the distance from
the catch-pin midpoint to the target, $h_t$ the pin height above the arms,
$\theta_t$ the tilt in radians, and $\Delta f_t$ the fuel consumed this step.
Let $n_t=\max(0,1-d_t/150)$. The proximity factor is
$q_t=1+20n_t$ for horizontal error and $1+40n_t$ for speed. The desired
descent speed is $v^{\text{des}}_y=-\min(45,\sqrt{8h_t})$ above 6 m and
$-\min(1.2,0.5h_t)$ below it. The per-step reward (before multiplying by
`rewardScale = 0.01`) is:

$$
\begin{aligned}
r_t = {} & 500 \frac{d_{t-1}-d_t}{100} \\
        &- 10 \frac{\lVert \mathbf p_t^{xy}-\mathbf p_{\text{target}}^{xy}\rVert}{100} q_t
        - 20 \theta_t
        - 0.05 \frac{\lVert \mathbf v_t\rVert}{100} (1+40n_t) \\
        &- 100 \frac{\lVert \boldsymbol\omega_t\rVert}{5}
        - 0.0001 \Delta f_t
        - 5
        - 2 \min\!\left(\left(\frac{\max(0,v^{\text{des}}_y-v_{y,t})}{20}\right)^2, 16\right) \\
        &- 2 \frac{|v_{x,t}-v^{\text{des}}_x|+|v_{z,t}-v^{\text{des}}_z|}{10}
\end{aligned}
$$

where $v^{\text{des}}_x=\operatorname{clip}(0.08(18-p_{x,t}),-10,10)$ and
$v^{\text{des}}_z=\operatorname{clip}(0.08(-p_{z,t}),-10,10)$. The descent
penalty is one-sided: it only charges descent faster than the braking curve,
so the initial high-altitude state is not heavily penalized. Progress is
potential-based; the time penalty removes the slow-descent plateau.

Terminal contributions:

| Event | Reward |
|---|---|
| Valid catch (all conditions met) | $+R_{\text{catch}}$ (large) |
| Crash / excessive impact speed | $-P_{\text{crash}}$ |
| Unsafe tower contact (not a valid catch) | $-P_{\text{unsafe}}$ |
| Out of bounds / missed tower | $-P_{\text{miss}}$ |
| Episode timeout without catch | $-P_{\text{timeout}}$ |

**Avoiding degenerate policies.**

- The catch reward is only granted by `CatchValidator`, never by proximity.
- A constant negative time penalty removes the incentive to hover indefinitely.
- The progress term is potential-based ($d_{t-1}-d_t$), so hovering yields zero
  progress and still pays the time penalty.
- If a proximity bonus is added, it must be gated on continued descent and
  documented here before enabling.

All weights are configurable in `EpisodeConfig` and are recorded in every run.
The initial weights are starting points for tuning, not claims of optimality.
`RewardCalculator` returns the step reward plus any terminal reward; the
individual components are reported in `info` so a test can verify that they sum
to the scalar reward. The mock bridge mirrors the same component names and
cumulative `info["episode_reward"]` semantics.

## Termination and truncation

In the Unity bridge, `terminated=True` on a valid catch, unsafe tower contact,
or a detected crash. `truncated=True` when `max_episode_steps` is reached without
a terminal event. Terminal events win on the limit step, so `terminated` and
`truncated` are never both true. The mock additionally uses its reference
ground-impact rule for crash detection;
agents should rely on `terminated`, `truncated`, and `info["termination_reason"]`
rather than assuming a particular failure mechanism.

`info` includes `catch_success`, `position_error`, `relative_velocity`,
`orientation_error`, `fuel_used`, `termination_reason`, `episode_reward` and the
reward breakdown (`reward_progress`, `reward_alignment`, `reward_orientation`,
`reward_velocity`, `reward_angular`, `reward_fuel`, `reward_time`,
`reward_descent`, `reward_lateral_velocity`, `reward_action`,
`reward_terminal`). All reported reward components are already multiplied by
`rewardScale` (the terminal component also includes its scaled terminal
reward), so they sum to the returned scalar `reward`. Do not apply another
Unity reward scale in your agent unless you intentionally want a second scaling.
`position_error`, `relative_velocity` and `orientation_error` are reported from
the **live state on every step**; catch-only validator results replace them on
success. This keeps comparison metrics meaningful for failed episodes too.

Phase 4 implements the validator in `Scripts/Catching/CatchValidator.cs`. It
checks arm-tip/hardpoint distance, vertical and horizontal alignment, tilt,
relative and angular velocity, arm engagement, a dwell time and the absence of
unsafe tower contact. Alignment tolerances are 2.8 m tip distance, 2.0 m
vertical and 2.0 m horizontal (`CatchConfig.asset`); safety limits remain
6° tilt, 4 m/s catch speed and 12°/s angular rate. All conditions must hold; a tower touch alone sets
`unsafe_contact` and a failure reason, never `catch_success=True`. The arm meshes
and catch pins have physics colliders; intended arm/pin contact is distinguished
from unintended tower contact. After the dwell requirement passes, a fixed joint
latches the booster to the arm until `ResetCatch()` releases it. Arm state and
engagement flags are exposed through `GetArmState()` for the observation vector.

## Episode statistics

Every episode is recorded with: seed, steps, return, success flag, component
rewards, fuel used, final position/velocity/orientation errors, and step counter
type. These feed directly into the comparison framework.

## Scenes

| Scene | Purpose | Properties |
|---|---|---|
| `Training.unity` | Fast, headless-friendly data collection | minimal rendering, fixed physics timestep, optional parallel workers, automated resets |
| `Visualization.unity` | Demonstration | full models, plumes, animated arms, multiple cameras, live telemetry overlay |

Both scenes reference the **same** C# physics and catching components; only
presentation differs. Training does not depend on the visualization scene.

## Integration tests (Phase 5)

Implemented: `python/tests/integration/test_unity_bridge.py` starts a local UDP
mock server speaking the same JSON protocol as `ChopstickBridge.cs` and verifies
reset, step, timeout handling, stale episode/step rejection, finite observations,
the Gymnasium wrapper, reward-component sums, arm-state signs and discrete
action mapping. `scripts/check_bridge.py` performs a reset plus five steps
against a live Unity editor. Live bridge smoke checks are separate from the
multi-seed benchmark evidence required by [RESULTS.md](RESULTS.md).

1. Reset returns the documented observation shape and finite values.
2. A zero action produces the documented gravity response.
3. Full throttle produces upward acceleration consistent with PHYSICS.md.
4. `step()` round-trips all eight controls and reports them in `info`.
5. Reward components sum to the returned scalar reward.
6. Success is only possible through the catch validator; touching the tower
   elsewhere never yields `catch_success=True`.
7. A seeded reset reproduces the same initial observation and wind.

### Tested limits and remaining transport risks

`python/tests/integration/test_bridge_robustness.py` exercises malformed and
boundary UDP inputs against both `UnityBridge` (client) and `MockUnityServer`
(server) over loopback sockets with bounded timeouts:

- **Tested limits (client and mock server):**
  - Invalid UTF-8 sequences, empty payloads, truncated JSON, and non-object JSON
    (`null`, numbers, arrays, strings).
  - Wrong field types and non-finite numbers (`bool` masquerading as `int`,
    wrong `action` or `observation` lengths, `NaN`/`Inf`, non-boolean flags).
  - Oversized datagrams exceeding `max_datagram_bytes` (default `65535` bytes,
    and smaller configured limits) and near-64 KiB UDP payloads.
  - Duplicate packets and stale `episode_id`/`step_index` requests (including
    reset sequencing) or responses, verifying bounded `{"error": ...}` replies
    or `BridgeProtocolError` without advancing simulation state.
- **Remaining transport risks:**
  - **Unity C# bridge parity:** `ChopstickBridge.cs` drops malformed or stale
    packets in `ListenLoop`/`ProcessIncoming` with a warning instead of
    returning a structured error response, and binds `new UdpClient(port)` to
    all interfaces without authentication until #14 and #36 are implemented.
  - **Unauthenticated UDP:** Packets on loopback or a local network have no
    origin authentication or encryption; an attacker on the same host or network
    can spoof resets or drop/delay packets.
  - **Single-packet assumption:** UDP provides no ordering or delivery
    guarantees beyond `episode_id`/`step_index` checks; packet loss surfaces as
    `BridgeTimeoutError` rather than automatic retransmission.

"""Local stand-in for Unity used by tests and algorithm smoke runs.

It uses the reference dynamics and catch rules from utilities/, so integration
tests can exercise the real bridge and Gymnasium wrapper without the Editor.
It is NOT a replacement for the Unity simulation in reported results.
"""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import replace
from typing import Any

import numpy as np

from chopstick_rl.environment.reset_options import (
    RESET_OPTIONS_VERSION,
    resolve_reset_options,
)
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    EXPECTED_OBSERVATION_VERSION,
)
from chopstick_rl.utilities.reference_catch import (
    ArmState,
    CatchCriteria,
    CatchMeasurement,
    CatchMechanism,
    evaluate_catch,
)
from chopstick_rl.utilities.reference_dynamics import (
    Control,
    PhysicsConfig,
    RocketState,
    wind_at,
)
from chopstick_rl.utilities.reference_dynamics import (
    step as dynamics_step,
)

DT = 0.01
TARGET = np.array([18.0, 74.0, 0.0])
# Unity RocketPhysicsConfig defaults used to scale wind options.
MAX_WIND_SPEED = 12.0
GUST_RATE = 0.08


def _observation(
    state: RocketState,
    arms_closed: bool | ArmState = False,
    control: Control | None = None,
    wind: np.ndarray | None = None,
) -> list[float]:
    """Build the same 36-float vector as ObservationBuilder.cs."""
    position = state.position / 100.0
    velocity = state.velocity / 100.0
    angular = state.angular_velocity / 5.0
    relative = (state.position - TARGET) / 100.0
    # Matches CatchValidator.GetArmState(): the positive arm angle is +1 when
    # open and the negative arm angle is -1 when open.
    if isinstance(arms_closed, ArmState):
        positive, negative = arms_closed.normalized_angles()
        arms = [positive, negative, 1.0 if arms_closed.both_arms_engaged else 0.0]
    else:
        arms = [0.0, 0.0, 1.0] if arms_closed else [1.0, -1.0, 0.0]
    control = control or Control()
    wind = np.zeros(3) if wind is None else wind
    air_velocity = state.velocity - wind
    density = 1.225 * float(np.exp(-max(0.0, state.position[1]) / 8500.0))
    dynamic_pressure = 0.5 * density * float(np.dot(air_velocity, air_velocity))
    return [float(value) for value in [
        *position,
        *velocity,
        *state.quaternion,
        *angular,
        state.fuel / 350_000.0,
        *(TARGET / 100.0),
        *relative,
        *velocity,
        0.0, 0.0, 0.0, 1.0,
        *arms[:3],
        *(wind / MAX_WIND_SPEED),
        control.fin_pitch,
        control.fin_yaw,
        dynamic_pressure / 10000.0,
    ]]


class MockUnityBridge:
    """In-process implementation of the bridge request/response contract."""

    def __init__(self, seed: int = 42, max_steps: int = 2000) -> None:
        self.physics = PhysicsConfig()
        self.criteria = CatchCriteria()
        self.mechanism = CatchMechanism(self.criteria)
        self.max_steps = max_steps
        self.episode_id = -1
        self.step_index = 0
        self.steps = 0
        self.previous_distance = 0.0
        self.previous_fuel = 0.0
        self.terminal_applied = False
        self.episode_reward = 0.0
        self.terminal_reward = 0.0
        self.state = RocketState(position=np.array([18.0, 500.0, 0.0]))
        self._apply_reset(seed)  # brings episode_id to 0 before the first request

    def reset(self, seed: int, *, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start a deterministic episode."""
        return self.exchange(
            reset=True, seed=seed, action=[0.0] * ACTION_SIZE, reset_options=options
        )

    def _apply_reset(self, seed: int, options: dict[str, Any] | None = None) -> None:
        # Resolve first so that a rejected reset leaves the episode untouched.
        resolved = resolve_reset_options({} if options is None else options)
        if options and options.get("seed", seed) != seed:
            raise ValueError("options.seed: conflicts with the request seed")
        initial = resolved["initial_state"]
        wind = resolved["wind"]
        self.wind_seed = seed
        self.wind_enabled = bool(wind)
        self.wind_config = replace(
            self.physics, wind_speed_max=wind.get("max_speed", MAX_WIND_SPEED)
        )
        self.wind_time_scale = wind.get("gust_rate", GUST_RATE) / GUST_RATE
        self.episode_id += 1
        self.mechanism.reset()
        self.step_index = 0
        self.steps = 0
        self.terminal_applied = False
        self.episode_reward = 0.0
        self.terminal_reward = 0.0
        rng = np.random.default_rng(seed)
        half_tilt = np.radians(initial.get("tilt_degrees", 0.0)) / 2.0
        self.initial_fuel = initial.get("fuel_fraction", 1.0) * self.physics.propellant_mass
        self.state = RocketState(
            position=np.array(initial.get("position", [18.0, 500.0, 0.0]))
            + rng.normal(0, 0.1, 3),
            velocity=np.array(initial.get("velocity", [0.0, 0.0, 0.0])),
            quaternion=np.array([0.0, 0.0, np.sin(half_tilt), np.cos(half_tilt)]),
            fuel=self.initial_fuel,
        )
        self.previous_distance = float(
            np.linalg.norm(self.state.position + np.array([0.0, 66.0, 0.0]) - TARGET)
        )
        self.previous_fuel = self.state.fuel

    def _wind(self) -> np.ndarray:
        if not self.wind_enabled:
            return np.zeros(3)
        return wind_at(
            self.steps * DT * self.wind_time_scale, self.wind_config, self.wind_seed
        )

    def step(
        self, action: list[float], *, arm_closed: bool | None = None
    ) -> dict[str, Any]:
        """Advance the mock dynamics by one step."""
        return self.exchange(reset=False, seed=0, action=action, arm_closed=arm_closed)

    def exchange(
        self,
        *,
        reset: bool,
        seed: int,
        action: list[float],
        arm_closed: bool | None = None,
        reset_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Same signature as UnityBridge.exchange."""
        control = Control()
        if reset:
            self._apply_reset(seed, reset_options)
            pin = self.state.position + np.array([0.0, 66.0, 0.0])
            tilt = float(np.degrees(np.arccos(np.clip(self.state.quaternion[3], -1.0, 1.0))) * 2.0)
            response = {
                "episode_id": self.episode_id,
                "step_index": 0,
                "observation": _observation(
                    self.state, self.mechanism.state(), control, self._wind()
                ),
                "reward": 0.0,
                "terminated": False,
                "truncated": False,
                "info": {
                    "observation_version": EXPECTED_OBSERVATION_VERSION,
                    "catch_success": False,
                    "position_error": float(np.linalg.norm(pin - TARGET)),
                    "relative_velocity": float(np.linalg.norm(self.state.velocity)),
                    "orientation_error": tilt,
                    "fuel_used": 0.0,
                    "termination_reason": "",
                    "reward_progress": 0.0,
                    "reward_alignment": 0.0,
                    "reward_orientation": 0.0,
                    "reward_velocity": 0.0,
                    "reward_angular": 0.0,
                    "reward_fuel": 0.0,
                    "reward_time": 0.0,
                    "reward_descent": 0.0,
                    "reward_lateral_velocity": 0.0,
                    "reward_action": 0.0,
                    "reward_terminal": 0.0,
                    "episode_reward": 0.0,
                },
            }
            if reset_options:
                response["reset_options_version"] = RESET_OPTIONS_VERSION
            return response

        self.mechanism.set_closed(arm_closed)
        control = Control(*[float(value) for value in action])
        if not self.mechanism.caught:
            self.state = dynamics_step(
                self.state,
                control,
                self.wind_config,
                DT,
                self.steps * DT * self.wind_time_scale,
                use_wind=self.wind_enabled,
                wind_seed=self.wind_seed,
            )
        self.steps += 1
        self.step_index += 1

        pin = self.state.position + np.array([0.0, 66.0, 0.0])
        distance = float(np.linalg.norm(pin - TARGET))
        vertical_error = abs(float(pin[1] - TARGET[1]))
        horizontal_error = float(np.linalg.norm(pin[0::2] - TARGET[0::2]))
        tilt = float(np.degrees(np.arccos(np.clip(self.state.quaternion[3], -1.0, 1.0))) * 2.0)
        relative_velocity = float(np.linalg.norm(self.state.velocity))
        angular_velocity = float(np.degrees(np.linalg.norm(self.state.angular_velocity)))
        aligned = (
            distance <= self.criteria.tip_distance_tolerance
            and vertical_error <= self.criteria.vertical_tolerance
            and horizontal_error <= self.criteria.horizontal_tolerance
        )
        safe = (
            tilt <= self.criteria.max_tilt_degrees
            and relative_velocity <= self.criteria.max_catch_speed
            and angular_velocity <= self.criteria.max_angular_speed_degrees
        )
        arm_state = self.mechanism.step(
            DT, pin_distance=distance, alignment_safe=aligned and safe
        )
        measurement = CatchMeasurement(
            tip_distance=distance,
            vertical_error=vertical_error,
            horizontal_error=horizontal_error,
            tilt_degrees=tilt,
            relative_velocity=relative_velocity,
            angular_velocity_degrees=angular_velocity,
            both_arms_engaged=arm_state.both_arms_engaged,
            unsafe_contact=False,
            dwell_seconds=arm_state.dwell_seconds,
        )
        caught, reason = evaluate_catch(measurement, self.criteria)
        if caught:
            self.mechanism.latch()
            self.state.velocity = np.zeros(3)
            self.state.angular_velocity = np.zeros(3)

        fuel_delta = max(0.0, self.previous_fuel - self.state.fuel)
        scale = 0.01
        near = max(0.0, 1.0 - distance / 150.0)
        progress = 500.0 * (self.previous_distance - distance) / 100.0
        horizontal = -10.0 * float(np.linalg.norm(pin[0::2] - TARGET[0::2])) / 100.0 * (1.0 + 20.0 * near)
        orientation = -20.0 * np.deg2rad(tilt)
        velocity_reward = -0.05 * float(np.linalg.norm(self.state.velocity)) / 100.0 * (1.0 + 40.0 * near)
        angular_reward = -100.0 * float(np.linalg.norm(self.state.angular_velocity)) / 5.0
        fuel_reward = -0.0001 * fuel_delta
        time_penalty = -5.0
        height = float(pin[1] - TARGET[1])
        if height > 6.0:
            desired_vy = -min(45.0, float(np.sqrt(max(0.0, 2.0 * 4.0 * height))))
        else:
            desired_vy = -float(np.clip(0.5 * max(height, 0.0), 0.0, 1.2))
        if height < -0.5:
            desired_vy = float(np.clip(-0.5 * height, 0.0, 2.0))
        over = max(0.0, desired_vy - float(self.state.velocity[1])) / 20.0
        descent_reward = -2.0 * min(over * over, 16.0)
        desired_vx = float(np.clip(0.08 * (TARGET[0] - float(pin[0])), -10.0, 10.0))
        desired_vz = float(np.clip(0.08 * (TARGET[2] - float(pin[2])), -10.0, 10.0))
        lateral_velocity_reward = -2.0 * (
            abs(float(self.state.velocity[0]) - desired_vx)
            + abs(float(self.state.velocity[2]) - desired_vz)
        ) / 10.0
        step_reward = (
            progress
            + horizontal
            + orientation
            + velocity_reward
            + angular_reward
            + fuel_reward
            + time_penalty
            + descent_reward
            + lateral_velocity_reward
        ) * scale
        self.previous_distance = distance
        self.previous_fuel = self.state.fuel

        crashed = bool(not caught and self.state.position[1] < 0.0)
        terminated = caught or crashed
        # Terminal events win at the time limit so agents never receive both
        # flags for one transition.
        truncated = self.steps >= self.max_steps and not terminated
        self.terminal_reward = 0.0
        if (terminated or truncated) and not self.terminal_applied:
            self.terminal_reward = (
                20000.0 if caught else -20000.0 if crashed else -5000.0
            ) * scale
            step_reward += self.terminal_reward
            reason = "catch_validated" if caught else "crash" if crashed else "timeout"
            self.terminal_applied = True
        elif caught:
            reason = "catch_validated"
        self.episode_reward += step_reward

        return {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "observation": _observation(self.state, arm_state, control, self._wind()),
            "reward": float(step_reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "info": {
                "observation_version": EXPECTED_OBSERVATION_VERSION,
                "catch_success": bool(caught),
                "position_error": distance,
                "relative_velocity": measurement.relative_velocity,
                "orientation_error": tilt,
                "fuel_used": self.initial_fuel - self.state.fuel,
                "termination_reason": reason if terminated or truncated else "",
                "reward_progress": float(progress * scale),
                "reward_alignment": float(horizontal * scale),
                "reward_orientation": float(orientation * scale),
                "reward_velocity": float(velocity_reward * scale),
                "reward_angular": float(angular_reward * scale),
                "reward_fuel": float(fuel_reward * scale),
                "reward_time": float(time_penalty * scale),
                "reward_descent": float(descent_reward * scale),
                "reward_lateral_velocity": float(lateral_velocity_reward * scale),
                "reward_action": 0.0,
                "reward_terminal": float(self.terminal_reward),
                "episode_reward": float(self.episode_reward),
            },
        }


class MockUnityServer:
    """UDP server that speaks the bridge protocol using MockUnityBridge."""

    def __init__(self, port: int, bridge: MockUnityBridge | None = None) -> None:
        self.port = port
        self.bridge = bridge or MockUnityBridge()
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.settimeout(0.2)
        self.running = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        """Begin serving requests."""
        self.running.set()
        self.thread.start()

    def _serve(self) -> None:
        while self.running.is_set():
            try:
                raw, address = self.socket.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                request = json.loads(raw.decode("utf-8"))
                arm_closed = (
                    bool(request["arm_closed"])
                    if request.get("has_arm_command", False)
                    else None
                )
                response = self.bridge.exchange(
                    reset=bool(request["reset"]),
                    seed=int(request["seed"]),
                    action=[float(value) for value in request["action"]],
                    arm_closed=arm_closed,
                    reset_options=request.get("reset_options"),
                )
            except (KeyError, ValueError, TypeError) as exc:
                response = {"error": str(exc)}
            self.socket.sendto(
                json.dumps(response, separators=(",", ":")).encode("utf-8"), address
            )

    def stop(self) -> None:
        """Stop serving and close the socket."""
        self.running.clear()
        self.socket.close()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


def free_port() -> int:
    """Ask the OS for an available UDP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])

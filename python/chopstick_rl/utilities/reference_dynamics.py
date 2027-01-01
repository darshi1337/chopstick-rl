"""Reference implementation of the CHOPSTICK dynamics for verification only.

This module mirrors the equations in docs/PHYSICS.md and the C# RocketPhysics
component so they can be tested without the Unity Editor. It is NOT the
environment used by the RL agents; Unity remains authoritative. Differences:
the reference uses instantaneous actuation (no throttle/gimbal slew or ignition
delay) and an explicit Euler integrator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PhysicsConfig:
    """Physical parameters, matching RocketPhysicsConfig defaults."""

    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, -9.81, 0.0]))
    dry_mass: float = 25_000.0
    propellant_mass: float = 350_000.0
    max_thrust: float = 7_357_500.0
    specific_impulse: float = 330.0
    standard_gravity: float = 9.80665
    drag_coefficient_area: float = 8.0
    sea_level_density: float = 1.225
    density_scale_height: float = 8500.0
    inertia: np.ndarray = field(
        default_factory=lambda: np.array([1.2e7, 7.0e5, 1.2e7])
    )
    max_rcs_torque: np.ndarray = field(
        default_factory=lambda: np.array([4.0e6, 2.0e6, 4.0e6])
    )
    max_gimbal_degrees: float = 7.0
    max_fin_degrees: float = 20.0
    fin_pitch_torque_per_pressure: float = 250.0
    fin_yaw_torque_per_pressure: float = 250.0
    fin_drag_area: float = 6.0
    wind_speed_max: float = 12.0


@dataclass
class Control:
    """The eight continuous control channels."""

    throttle: float = 0.0
    gimbal_x: float = 0.0
    gimbal_z: float = 0.0
    rcs_pitch: float = 0.0
    rcs_yaw: float = 0.0
    rcs_roll: float = 0.0
    fin_pitch: float = 0.0
    fin_yaw: float = 0.0


@dataclass
class RocketState:
    """Minimal rigid-body state."""

    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    fuel: float = 350_000.0


def atmospheric_density(altitude: float, config: PhysicsConfig) -> float:
    """Exponential density approximation: rho0 * exp(-h / H)."""
    return float(config.sea_level_density * np.exp(-max(0.0, altitude) / config.density_scale_height))


def thrust_direction(gimbal_x_degrees: float, gimbal_z_degrees: float) -> np.ndarray:
    """Body-frame thrust direction: up at zero gimbal, +X/+Z for positive gimbal."""
    gx = np.deg2rad(np.clip(gimbal_x_degrees, -90.0, 90.0))
    gz = np.deg2rad(np.clip(gimbal_z_degrees, -90.0, 90.0))
    return np.array([np.sin(gx), np.cos(gx) * np.cos(gz), np.sin(gz)])


def fuel_flow(thrust: float, config: PhysicsConfig) -> float:
    """Propellant mass flow in kg/s."""
    return max(0.0, thrust) / (config.specific_impulse * config.standard_gravity)


def wind_at(time: float, config: PhysicsConfig, seed: int = 42) -> np.ndarray:
    """Deterministic pseudo-gust, used only for reference tests."""
    phase = seed * 0.017
    return config.wind_speed_max * np.array(
        [
            np.sin(time * 0.13 + phase),
            0.25 * np.sin(time * 0.21 + phase + 1.7),
            np.sin(time * 0.17 + phase + 3.1),
        ]
    )


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product for quaternions stored as (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def rotate_vector(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a vector by a unit quaternion."""
    vector_quat = np.array([*vector, 0.0])
    conjugate = np.array([-quaternion[0], -quaternion[1], -quaternion[2], quaternion[3]])
    return quat_multiply(quat_multiply(quaternion, vector_quat), conjugate)[:3]


def step(
    state: RocketState,
    control: Control,
    config: PhysicsConfig,
    dt: float,
    time: float = 0.0,
    use_wind: bool = False,
    wind_seed: int = 42,
) -> RocketState:
    """Advance one explicit-Euler physics step."""
    throttle = float(np.clip(control.throttle, 0.0, 1.0))
    thrust = throttle * config.max_thrust if state.fuel > 0.0 else 0.0
    fuel = max(0.0, state.fuel - fuel_flow(thrust, config) * dt)
    mass = config.dry_mass + fuel

    wind = wind_at(time, config, wind_seed) if use_wind else np.zeros(3)
    relative_velocity = state.velocity - wind
    density = atmospheric_density(state.position[1], config)
    drag = (
        -0.5
        * density
        * config.drag_coefficient_area
        * np.linalg.norm(relative_velocity)
        * relative_velocity
    )

    gimbal_x = np.clip(control.gimbal_x, -1.0, 1.0) * config.max_gimbal_degrees
    gimbal_z = np.clip(control.gimbal_z, -1.0, 1.0) * config.max_gimbal_degrees
    thrust_local = thrust_direction(gimbal_x, gimbal_z) * thrust
    thrust_world = rotate_vector(state.quaternion, thrust_local)

    dynamic_pressure = 0.5 * density * float(np.dot(relative_velocity, relative_velocity))
    fin_load = abs(control.fin_pitch) + abs(control.fin_yaw)
    speed = np.linalg.norm(relative_velocity)
    if speed > 1e-6:
        drag = drag - (relative_velocity / speed) * dynamic_pressure * config.fin_drag_area * (
            1.0 + 0.5 * fin_load
        )

    gravity_force = config.gravity * mass
    acceleration = (gravity_force + drag + thrust_world) / mass

    rcs_local = np.array(
        [
            np.clip(control.rcs_pitch, -1.0, 1.0) * config.max_rcs_torque[0],
            np.clip(control.rcs_roll, -1.0, 1.0) * config.max_rcs_torque[1],
            np.clip(control.rcs_yaw, -1.0, 1.0) * config.max_rcs_torque[2],
        ]
    )
    fin_local = np.array(
        [
            control.fin_pitch * config.fin_pitch_torque_per_pressure,
            0.0,
            control.fin_yaw * config.fin_yaw_torque_per_pressure,
        ]
    ) * dynamic_pressure
    engine_arm = rotate_vector(state.quaternion, np.array([0.0, -1.0, 0.0]))
    torque = (
        np.cross(engine_arm, thrust_world)
        + rotate_vector(state.quaternion, rcs_local)
        + rotate_vector(state.quaternion, fin_local)
    )
    inertia = config.inertia
    angular_acceleration = (torque - np.cross(state.angular_velocity, inertia * state.angular_velocity)) / inertia

    velocity = state.velocity + acceleration * dt
    position = state.position + velocity * dt
    angular_velocity = state.angular_velocity + angular_acceleration * dt
    spin = quat_multiply(state.quaternion, np.array([*angular_velocity, 0.0]))
    quaternion = state.quaternion + 0.5 * dt * spin
    quaternion /= np.linalg.norm(quaternion)

    return RocketState(position, velocity, quaternion, angular_velocity, fuel)


def simulate(
    initial: RocketState,
    control: Control,
    config: PhysicsConfig,
    dt: float,
    steps: int,
) -> RocketState:
    """Run a fixed number of steps with a constant command."""
    state = initial
    for index in range(steps):
        state = step(state, control, config, dt, time=index * dt)
    return state

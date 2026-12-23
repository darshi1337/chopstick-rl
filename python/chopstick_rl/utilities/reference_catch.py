"""Reference catch validation and arm mechanics for tests and the local mock.

Mirrors Chopstick.Catching.CatchValidator and CatchingArm. Unity remains
authoritative for the live physics simulation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CatchCriteria:
    """Tolerances in metres, degrees and seconds."""

    tip_distance_tolerance: float = 2.8
    vertical_tolerance: float = 2.0
    horizontal_tolerance: float = 2.0
    max_tilt_degrees: float = 6.0
    max_catch_speed: float = 4.0
    max_angular_speed_degrees: float = 12.0
    min_dwell_seconds: float = 0.15
    open_angle_degrees: float = 25.0
    closed_angle_degrees: float = 0.0
    arm_speed_degrees_per_second: float = 18.0
    arm_engaged_tolerance_degrees: float = 1.5
    arm_close_distance: float = 12.0


@dataclass
class CatchMeasurement:
    """Measurements of one physics step, normally produced by Unity."""

    tip_distance: float
    vertical_error: float
    horizontal_error: float
    tilt_degrees: float
    relative_velocity: float
    angular_velocity_degrees: float
    both_arms_engaged: bool
    unsafe_contact: bool
    dwell_seconds: float


@dataclass
class ArmState:
    """Signed angles and engagement state for the two articulated arms."""

    positive_angle_degrees: float = 25.0
    negative_angle_degrees: float = -25.0
    positive_engaged: bool = False
    negative_engaged: bool = False
    dwell_seconds: float = 0.0

    @property
    def both_arms_engaged(self) -> bool:
        return self.positive_engaged and self.negative_engaged

    def normalized_angles(
        self, open_angle_degrees: float = 25.0, closed_angle_degrees: float = 0.0
    ) -> tuple[float, float]:
        """Return the observation signs used by CatchValidator.GetArmState()."""
        span = max(0.001, abs(open_angle_degrees - closed_angle_degrees))
        positive = (self.positive_angle_degrees - closed_angle_degrees) / span
        negative = (self.negative_angle_degrees - closed_angle_degrees) / span
        return (_clamp(positive, -1.0, 1.0), _clamp(negative, -1.0, 1.0))


class CatchMechanism:
    """Fixed-step arm travel, automatic proximity control and catch dwell."""

    def __init__(self, criteria: CatchCriteria | None = None) -> None:
        self.criteria = criteria or CatchCriteria()
        self.commanded_closed: bool | None = None
        self.caught = False
        self.positive_angle = self.criteria.open_angle_degrees
        self.negative_angle = -self.criteria.open_angle_degrees
        self.dwell_seconds = 0.0

    def reset(self) -> None:
        self.commanded_closed = None
        self.caught = False
        self.positive_angle = self.criteria.open_angle_degrees
        self.negative_angle = -self.criteria.open_angle_degrees
        self.dwell_seconds = 0.0

    def set_closed(self, closed: bool | None) -> None:
        """Set an explicit command, or None to restore proximity control."""
        if not self.caught:
            self.commanded_closed = closed

    def state(self) -> ArmState:
        tolerance = self.criteria.arm_engaged_tolerance_degrees
        closed = self.criteria.closed_angle_degrees
        return ArmState(
            positive_angle_degrees=self.positive_angle,
            negative_angle_degrees=self.negative_angle,
            positive_engaged=abs(self.positive_angle - closed) <= tolerance,
            negative_engaged=abs(self.negative_angle - closed) <= tolerance,
            dwell_seconds=self.dwell_seconds,
        )

    def step(self, dt: float, *, pin_distance: float, alignment_safe: bool) -> ArmState:
        """Advance both arms and update dwell for one fixed physics step."""
        if self.caught or dt <= 0.0:
            return self.state()

        should_close = (
            self.commanded_closed
            if self.commanded_closed is not None
            else pin_distance < self.criteria.arm_close_distance
        )
        positive_target = (
            self.criteria.closed_angle_degrees
            if should_close
            else self.criteria.open_angle_degrees
        )
        negative_target = (
            self.criteria.closed_angle_degrees
            if should_close
            else -self.criteria.open_angle_degrees
        )
        travel = self.criteria.arm_speed_degrees_per_second * dt
        self.positive_angle = _move_towards(self.positive_angle, positive_target, travel)
        self.negative_angle = _move_towards(self.negative_angle, negative_target, travel)

        if alignment_safe and self.state().both_arms_engaged:
            self.dwell_seconds += dt
        else:
            self.dwell_seconds = 0.0
        return self.state()

    def latch(self) -> None:
        """Keep a validated catch attached and prevent further arm motion."""
        self.caught = True
        self.commanded_closed = True


def evaluate_catch(measurement: CatchMeasurement, criteria: CatchCriteria) -> tuple[bool, str]:
    """Return (success, reason). Every condition must pass at once."""
    if measurement.unsafe_contact:
        return False, "unsafe_contact"
    if measurement.tip_distance > criteria.tip_distance_tolerance:
        return False, "misaligned"
    if measurement.vertical_error > criteria.vertical_tolerance:
        return False, "wrong_height"
    if measurement.horizontal_error > criteria.horizontal_tolerance:
        return False, "wrong_horizontal_alignment"
    if measurement.tilt_degrees > criteria.max_tilt_degrees:
        return False, "bad_orientation"
    if measurement.relative_velocity > criteria.max_catch_speed:
        return False, "unsafe_velocity"
    if measurement.angular_velocity_degrees > criteria.max_angular_speed_degrees:
        return False, "unsafe_spin"
    if not measurement.both_arms_engaged:
        return False, "arms_not_engaged"
    if measurement.dwell_seconds < criteria.min_dwell_seconds:
        return False, "insufficient_dwell"
    return True, "catch_validated"


def _move_towards(current: float, target: float, max_delta: float) -> float:
    if abs(target - current) <= max_delta:
        return target
    return current + max_delta if target > current else current - max_delta


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))

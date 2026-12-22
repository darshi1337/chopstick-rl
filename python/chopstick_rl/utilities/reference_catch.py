"""Reference implementation of the catch validation rules (tests only).

Mirrors Chopstick.Catching.CatchValidator. The Unity component remains
authoritative; this module lets the conditions be verified without the Editor.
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

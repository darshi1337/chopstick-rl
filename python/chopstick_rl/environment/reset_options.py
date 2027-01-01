"""Version 1 of the ``reset(options=...)`` schema.

``ResetOptions.cs`` mirrors these rules; ``contracts/reset_options.json`` holds
the cases both implementations are tested against.
"""

from __future__ import annotations

from typing import Any

RESET_OPTIONS_VERSION = 1
MAX_SEED = 2**31 - 1
TOP_LEVEL_KEYS = ("version", "preset", "seed", "initial_state", "wind")

# section -> field -> (low, high); a tuple of bounds marks an [x, y, z] vector
FIELDS: dict[str, dict[str, Any]] = {
    "initial_state": {
        "position": ((-500.0, 500.0), (10.0, 2000.0), (-500.0, 500.0)),
        "velocity": ((-150.0, 150.0),) * 3,
        "tilt_degrees": (0.0, 45.0),
        "fuel_fraction": (0.0, 1.0),
    },
    "wind": {
        "max_speed": (0.0, 50.0),
        "gust_rate": (0.0, 1.0),
    },
}

# "nominal" keeps the defaults of whichever backend is running.
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "easy": {
        "initial_state": {"position": [18.0, 300.0, 0.0], "tilt_degrees": 0.0},
        "wind": {"max_speed": 0.0},
    },
    "nominal": {},
    "hard": {
        "initial_state": {"position": [30.0, 600.0, 10.0], "tilt_degrees": 8.0},
        "wind": {"max_speed": 18.0},
    },
}


def _fail(path: str, message: str) -> None:
    raise ValueError(f"{path}: {message}")


def _check_object(path: str, value: Any, keys: tuple[str, ...]) -> None:
    if not isinstance(value, dict):
        _fail(path, "expected an object")
    for key in value:
        if key not in keys:
            _fail(f"{path}.{key}", "unknown key")


def _number(path: str, value: Any, bounds: tuple[float, float]) -> float:
    low, high = bounds
    # The range test also rejects NaN, infinities and oversized integers.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not low <= value <= high
    ):
        _fail(path, f"expected a number in [{low:g}, {high:g}]")
    return float(value)


def _integer(path: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        _fail(path, f"expected an integer in [{low}, {high}]")
    return value


def resolve_reset_options(options: Any) -> dict[str, dict[str, Any]]:
    """Validate ``options`` and return the overrides with the preset expanded.

    Raises ``ValueError`` whose message starts with the path of the bad field.
    """
    resolved: dict[str, dict[str, Any]] = {section: {} for section in FIELDS}
    _check_object("options", options, TOP_LEVEL_KEYS)
    if not options:
        return resolved
    if "version" not in options:
        _fail("options.version", "required")
    _integer("options.version", options["version"], RESET_OPTIONS_VERSION, RESET_OPTIONS_VERSION)
    if "seed" in options:
        _integer("options.seed", options["seed"], 0, MAX_SEED)
    if "preset" in options:
        name = options["preset"]
        if not isinstance(name, str) or name not in PRESETS:
            _fail("options.preset", f"expected one of {', '.join(PRESETS)}")
        for section, values in PRESETS[name].items():
            resolved[section].update(values)
    for section, fields in FIELDS.items():
        if section not in options:
            continue
        _check_object(f"options.{section}", options[section], tuple(fields))
        for key, value in options[section].items():
            path = f"options.{section}.{key}"
            bounds = fields[key]
            if isinstance(bounds[0], tuple):
                if not isinstance(value, (list, tuple)) or len(value) != len(bounds):
                    _fail(path, f"expected an array of {len(bounds)} numbers")
                resolved[section][key] = [
                    _number(f"{path}[{index}]", item, bounds[index])
                    for index, item in enumerate(value)
                ]
            else:
                resolved[section][key] = _number(path, value, bounds)
    return resolved

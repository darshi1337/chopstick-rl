"""Write and check the manifest of a training or evaluation run.

Example:
    python -m chopstick_rl.evaluation.verify_run ../experiments/results/ppo_seed1

The manifest detects files that changed after the run. It is not a signature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

MANIFEST_NAME = "manifest.json"
SCHEMA_VERSION = 1
CHECKPOINT = "checkpoints/latest.pt"
REQUIRED_FILES = (
    "config.yaml",
    "episodes.csv",
    "summary.json",
    "run_metadata.json",
    CHECKPOINT,
)
ENVIRONMENT_KEYS = (
    "python",
    "platform",
    "torch",
    "packages",
    "use_mock",
    "action_size",
    "observation_size",
    "config_hash",
)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _checkpoints(run: Path) -> list[str]:
    return sorted(
        path.relative_to(run).as_posix() for path in (run / "checkpoints").glob("*.pt")
    )


def write_manifest(run_dir: str | Path) -> Path:
    """Hash the artifacts of a finished run into ``manifest.json``."""
    run = Path(run_dir)
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    names = sorted(set(REQUIRED_FILES) | set(_checkpoints(run)))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "files": {name: file_sha256(run / name) for name in names},
        "code": metadata["git"],
        "environment": {key: metadata[key] for key in ENVIRONMENT_KEYS},
    }
    path = run / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def _check_files(run: Path, files: dict[str, str]) -> list[str]:
    problems = [
        f"{name} is not listed in the manifest"
        for name in sorted(set(REQUIRED_FILES) | set(_checkpoints(run)))
        if name not in files
    ]
    for name, expected in files.items():
        path = run / name
        if not path.resolve().is_relative_to(run.resolve()):
            problems.append(f"{name} points outside the run directory")
        elif not path.is_file():
            problems.append(f"{name} is missing")
        elif file_sha256(path) != expected:
            problems.append(f"{name} was modified after the run")
    return problems


def _total(data: pd.DataFrame, column: str) -> float:
    return float(data[column].sum()) if column in data.columns else 0.0


def _mean(data: pd.DataFrame, column: str) -> float:
    if column not in data.columns or data.empty:
        return 0.0
    return float(data[column].mean())


def _check_summary(run: Path) -> list[str]:
    """Compare summary.json with the rows of episodes.csv."""
    summary: dict[str, Any] = json.loads(
        (run / "summary.json").read_text(encoding="utf-8")
    )
    data = pd.read_csv(run / "episodes.csv")
    expected = {
        "episodes": len(data),
        "recorded_episodes": len(data),
        "real_env_steps": _total(data, "steps"),
        "model_sim_steps": _total(data, "model_steps"),
        "search_sim_steps": _total(data, "search_steps"),
        "mean_reward": _mean(data, "episode_reward"),
        "success_rate": _mean(data, "catch_success"),
        "mean_steps": _mean(data, "steps"),
    }
    return [
        f"summary.json {key} is {summary[key]}, episodes.csv gives {value}"
        for key, value in expected.items()
        if not math.isclose(float(summary[key]), value, rel_tol=1e-9, abs_tol=1e-6)
    ]


def verify_run(run_dir: str | Path) -> list[str]:
    """Return every problem found in a run; an empty list means it verified."""
    run = Path(run_dir)
    path = run / MANIFEST_NAME
    if not path.is_file():
        return [f"{MANIFEST_NAME} is missing"]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["schema_version"] != SCHEMA_VERSION:
            return [f"unsupported manifest version {manifest['schema_version']}"]
        problems = _check_files(run, manifest["files"])
        return problems + _check_summary(run)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return [f"cannot verify run: {exc!r}"]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories to verify")
    args = parser.parse_args(argv)
    failed = False
    for run in args.runs:
        problems = verify_run(run)
        failed = failed or bool(problems)
        print(f"{'FAIL' if problems else 'OK'} {run}")
        for problem in problems:
            print(f"  {problem}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
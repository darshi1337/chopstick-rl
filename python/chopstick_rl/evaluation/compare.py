"""Build cross-run comparison tables and figures from episode CSVs.

Example:
    python -m chopstick_rl.evaluation.compare \
        --runs ../experiments/results/ppo_seed1 ../experiments/results/ppo_seed2 \
        --output-dir ../experiments/results/comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.metrics import load_episodes, summarize
from chopstick_rl.evaluation.verify_run import (
    CHECKPOINT,
    MANIFEST_NAME,
    file_sha256,
    verify_run,
)
from chopstick_rl.visualization.plots import (
    plot_catch_accuracy,
    plot_reward_curves,
    plot_success_rates,
    plot_summary,
)

COMPARISON_FILES = (
    "comparison_episodes.csv",
    "comparison_summary.csv",
    "comparison_summary.json",
    "reward_vs_steps.png",
    "success_vs_steps.png",
    "catch_accuracy.png",
    "algorithm_summary.png",
)


def run_pid_baseline(
    *,
    episodes: int = 5,
    seed: int = 1000,
    max_steps: int = 2000,
    use_mock: bool = False,
    host: str = "127.0.0.1",
    port: int = 55001,
) -> list[dict[str, Any]]:
    """Evaluate the PID reference controller in the shared environment."""
    config = {
        "environment": {
            "control_mode": "continuous",
            "unity_host": host,
            "unity_port": int(port),
        }
    }
    env = ChopstickEnv(config=config, use_unity=not use_mock)
    try:
        baseline = PIDBaseline({"max_steps": int(max_steps)})
        return baseline.run_episodes(env, episodes=episodes, seed=seed)
    finally:
        env.close()


def _registry_entry(run: Path, problems: list[str]) -> dict[str, Any]:
    """Link a run's plotted rows to its code revision and checkpoint."""
    csv_path = run if run.is_file() else run / "episodes.csv"
    entry: dict[str, Any] = {
        "run": str(run),
        "run_id": str(csv_path),
        "verified": not problems,
        "problems": problems,
    }
    if not problems:
        manifest = json.loads((run / MANIFEST_NAME).read_text(encoding="utf-8"))
        entry["manifest_sha256"] = file_sha256(run / MANIFEST_NAME)
        entry["code"] = manifest["code"]
        entry["checkpoint_sha256"] = manifest["files"][CHECKPOINT]
    return entry


def compare_runs(
    run_paths: list[str | Path],
    output_dir: str | Path,
    *,
    pid_rows: list[dict[str, Any]] | None = None,
    window: int = 10,
    curve_band: str = "std",
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Load runs, aggregate statistics and write every comparison artifact."""
    runs = [Path(path).resolve() for path in run_paths]
    checks = {run: verify_run(run) for run in runs}
    failures = [f"{run}: {'; '.join(found)}" for run, found in checks.items() if found]
    if failures and not allow_unverified:
        raise ValueError(
            "unverified runs (use --allow-unverified to include them):\n"
            + "\n".join(failures)
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    registry_path = output / "registry.json"
    registry_path.write_text(
        json.dumps([_registry_entry(run, checks[run]) for run in runs], indent=2),
        encoding="utf-8",
    )

    episodes = load_episodes(runs)
    if pid_rows:
        pid_frame = pd.DataFrame(pid_rows)
        if "run_id" not in pid_frame.columns:
            pid_frame["run_id"] = "pid"
        episodes = pd.concat([episodes, pid_frame], ignore_index=True)
    if episodes.empty:
        raise ValueError("comparison has no episodes")

    summary = summarize(episodes)
    episodes_path = output / "comparison_episodes.csv"
    summary_path = output / "comparison_summary.csv"
    with atomic_write(episodes_path) as temporary:
        episodes.to_csv(temporary, index=False)
    with atomic_write(summary_path) as temporary:
        summary.to_csv(temporary, index=False)

    plot_paths = {
        "reward": plot_reward_curves(episodes, output, band=curve_band),
        "success": plot_success_rates(episodes, output, window=window, band=curve_band),
        "catch_accuracy": plot_catch_accuracy(episodes, output),
        "summary": plot_summary(summary, output),
    }
    summary_records = [
        {key: (None if pd.isna(value) else value) for key, value in record.items()}
        for record in summary.to_dict(orient="records")
    ]
    report = {
        "runs": [str(path) for path in runs],
        "total_episodes": len(episodes),
        "algorithms": sorted(str(value) for value in episodes["algorithm"].unique()),
        "include_pid": bool(pid_rows),
        "window": int(window),
        "aggregation": "seed_level",
        "ci_method": "student_t_95",
        "curve_band": curve_band,
        "summary": summary_records,
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }
    report_path = output / "comparison_summary.json"
    with atomic_write(report_path) as temporary:
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "episodes": episodes_path,
        "summary": summary_path,
        "report": report_path,
        "registry": registry_path,
        "plots": plot_paths,
        "data": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    """Define the comparison CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="run directories containing episodes.csv",
    )
    parser.add_argument(
        "--output-dir", default="experiments/results/comparison"
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="compare runs whose manifest is missing or does not match",
    )
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument(
        "--curve-band",
        choices=("std", "ci95", "minmax"),
        default="std",
        help="uncertainty band rendered on across-seed learning curves",
    )
    parser.add_argument(
        "--include-pid",
        action="store_true",
        help="run the non-RL PID baseline and include it in the comparison",
    )
    parser.add_argument("--pid-episodes", type=int, default=5)
    parser.add_argument("--pid-seed", type=int, default=1000)
    parser.add_argument("--pid-max-steps", type=int, default=2000)
    parser.add_argument("--pid-host", default="127.0.0.1")
    parser.add_argument("--pid-port", type=int, default=55001)
    parser.add_argument(
        "--pid-use-mock",
        action="store_true",
        help="run the PID baseline against the mock bridge (smoke tests only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    pid_rows = None
    if args.include_pid:
        pid_rows = run_pid_baseline(
            episodes=args.pid_episodes,
            seed=args.pid_seed,
            max_steps=args.pid_max_steps,
            use_mock=args.pid_use_mock,
            host=args.pid_host,
            port=args.pid_port,
        )
    result = compare_runs(
        args.runs,
        args.output_dir,
        pid_rows=pid_rows,
        window=args.window,
        curve_band=args.curve_band,
        allow_unverified=args.allow_unverified,
    )
    print(result["data"].to_string(index=False))
    print(f"\nWrote comparison to {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

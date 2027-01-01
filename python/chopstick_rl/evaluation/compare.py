"""Build cross-run comparison tables and figures from episode CSVs.

Example:
    python -m chopstick_rl.evaluation.compare \
        --runs ../experiments/results/ppo_seed1 ../experiments/results/ppo_seed2 \
        --output-dir ../experiments/results/comparison
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.metrics import load_episodes, summarize
from chopstick_rl.visualization.plots import (
    plot_catch_accuracy,
    plot_reward_curves,
    plot_success_rates,
    plot_summary,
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


def _load_run_metadata(run_path: Path) -> dict[str, Any] | None:
    """Load run_metadata.json from a run directory if present."""
    if run_path.is_file():
        candidate = run_path.parent / "run_metadata.json"
    else:
        candidate = run_path / "run_metadata.json"
    if not candidate.is_file():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def _fail_or_warn(reasons: list[str], *, allow_mismatch: bool) -> None:
    """Raise ValueError or emit a loud UserWarning when protocol checks fail."""
    if not reasons:
        return
    message = "Incompatible comparison protocol: " + "; ".join(reasons)
    if allow_mismatch:
        warnings.warn(message, UserWarning, stacklevel=3)
        return
    raise ValueError(message)


def validate_comparison_protocol(
    run_paths: list[Path],
    episodes: pd.DataFrame,
    *,
    pid_rows: list[dict[str, Any]] | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Verify runs share compatible observation/action versions and evaluation seeds."""
    reasons: list[str] = []
    obs_versions: set[int] = set()
    act_versions: set[int] = set()
    obs_sizes: set[int] = set()
    act_sizes: set[int] = set()
    control_modes: set[str] = set()
    modes: set[str] = set()
    eval_seed_sets: list[tuple[str, tuple[int, ...]]] = []

    for run_path in run_paths:
        meta = _load_run_metadata(run_path)
        if meta is None:
            continue
        if meta.get("observation_version") is not None:
            obs_versions.add(int(meta["observation_version"]))
        if meta.get("action_version") is not None:
            act_versions.add(int(meta["action_version"]))
        if meta.get("observation_size") is not None:
            obs_sizes.add(int(meta["observation_size"]))
        if meta.get("action_size") is not None:
            act_sizes.add(int(meta["action_size"]))
        if meta.get("control_mode") is not None:
            control_modes.add(str(meta["control_mode"]))
        if meta.get("mode") is not None:
            modes.add(str(meta["mode"]))

        if meta.get("mode") == "eval" or meta.get("eval_seeds"):
            raw_eval_seeds = meta.get("eval_seeds")
            if raw_eval_seeds:
                eval_seed_tuple = tuple(sorted(int(s) for s in raw_eval_seeds))
                eval_seed_sets.append((run_path.name, eval_seed_tuple))
                train_seed = meta.get("train_seed")
                if train_seed is not None and int(train_seed) in eval_seed_tuple:
                    reasons.append(
                        f"run {run_path.name} evaluation seeds overlap train_seed={train_seed}"
                    )

    for col, target in (
        ("observation_version", obs_versions),
        ("action_version", act_versions),
    ):
        if col in episodes.columns:
            for val in episodes[col].dropna().unique():
                target.add(int(val))

    if "mode" in episodes.columns:
        for val in episodes["mode"].dropna().unique():
            modes.add(str(val))
    elif "seed_role" in episodes.columns:
        for val in episodes["seed_role"].dropna().unique():
            modes.add(str(val))

    if not eval_seed_sets and "mode" in episodes.columns and "seed" in episodes.columns:
        eval_mask = episodes["mode"] == "eval"
        if eval_mask.any():
            eval_df = episodes.loc[eval_mask]
            group_col = "run_id" if "run_id" in eval_df.columns else "algorithm"
            for label, grp in eval_df.groupby(group_col, sort=True):
                if str(label) == "pid":
                    continue
                eval_seed_sets.append(
                    (str(label), tuple(sorted(int(s) for s in grp["seed"].dropna().unique())))
                )

    if len(obs_versions) > 1:
        reasons.append(f"mismatched observation_version values: {sorted(obs_versions)}")
    if len(act_versions) > 1:
        reasons.append(f"mismatched action_version values: {sorted(act_versions)}")
    if len(obs_sizes) > 1:
        reasons.append(f"mismatched observation_size values: {sorted(obs_sizes)}")
    if len(act_sizes) > 1:
        reasons.append(f"mismatched action_size values: {sorted(act_sizes)}")
    if len(control_modes) > 1:
        reasons.append(f"mismatched control_mode values: {sorted(control_modes)}")
    if len(modes) > 1:
        reasons.append(f"cannot mix run modes {sorted(modes)}")

    if eval_seed_sets:
        if pid_rows:
            pid_seeds = tuple(sorted(int(r["seed"]) for r in pid_rows if "seed" in r))
            if pid_seeds:
                eval_seed_sets.append(("pid", pid_seeds))
        distinct_sets = {seeds for _, seeds in eval_seed_sets}
        if len(distinct_sets) > 1:
            details = ", ".join(f"{name}={list(seeds)}" for name, seeds in eval_seed_sets)
            reasons.append(f"evaluation seed sets differ across runs ({details})")

    _fail_or_warn(reasons, allow_mismatch=allow_mismatch)
    return {
        "modes": sorted(modes),
        "observation_versions": sorted(obs_versions),
        "action_versions": sorted(act_versions),
        "eval_seeds": list(eval_seed_sets[0][1]) if len({s for _, s in eval_seed_sets}) == 1 and eval_seed_sets else [],
        "protocol_mismatch_overridden": bool(allow_mismatch and reasons),
    }


def compare_runs(
    run_paths: list[str | Path],
    output_dir: str | Path,
    *,
    pid_rows: list[dict[str, Any]] | None = None,
    window: int = 10,
    curve_band: str = "std",
    allow_protocol_mismatch: bool = False,
) -> dict[str, Any]:
    """Load runs, aggregate statistics and write every comparison artifact."""
    runs = [Path(path).resolve() for path in run_paths]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    episodes = load_episodes(runs)
    protocol_info = validate_comparison_protocol(
        runs,
        episodes,
        pid_rows=pid_rows,
        allow_mismatch=allow_protocol_mismatch,
    )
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
    episodes.to_csv(episodes_path, index=False)
    summary.to_csv(summary_path, index=False)

    plot_paths = {
        "reward": plot_reward_curves(episodes, output, band=curve_band),
        "success": plot_success_rates(episodes, output, window=window, band=curve_band),
        "catch_accuracy": plot_catch_accuracy(episodes, output),
        "summary": plot_summary(summary, output, band=curve_band),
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
        "bootstrap_ci_resamples": 2000,
        "curve_band": curve_band,
        "protocol": protocol_info,
        "summary": summary_records,
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }
    report_path = output / "comparison_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "episodes": episodes_path,
        "summary": summary_path,
        "report": report_path,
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
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument(
        "--curve-band",
        choices=("std", "ci95", "bootstrap_ci95", "minmax"),
        default="std",
        help="uncertainty band rendered on across-seed learning curves",
    )
    parser.add_argument(
        "--allow-protocol-mismatch",
        action="store_true",
        help="warn instead of failing when runs use different eval seeds or env versions",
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
        allow_protocol_mismatch=args.allow_protocol_mismatch,
    )
    print(result["data"].to_string(index=False))
    print(f"\nWrote comparison to {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

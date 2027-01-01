"""Tests for run manifests, verification and the comparison gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from chopstick_rl.evaluation.compare import compare_runs
from chopstick_rl.evaluation.verify_run import main as verify_main
from chopstick_rl.evaluation.verify_run import verify_run, write_manifest
from chopstick_rl.training.train import main as train_main

ROOT = Path(__file__).resolve().parents[3]


def train_args(output: Path) -> list[str]:
    """Arguments for a short mock PPO run."""
    return [
        "--algorithm",
        "ppo",
        "--config",
        str(ROOT / "python" / "configs" / "ppo.yaml"),
        "--episodes",
        "2",
        "--max-steps",
        "4",
        "--use-mock",
        "--output-dir",
        str(output),
    ]


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("trained") / "run"
    assert train_main(train_args(output)) == 0
    return output


@pytest.fixture
def run_dir(trained_run: Path, tmp_path: Path) -> Path:
    """A private copy of the trained run that a test may damage."""
    return Path(shutil.copytree(trained_run, tmp_path / "run"))


def test_completed_run_verifies(run_dir: Path) -> None:
    assert verify_run(run_dir) == []
    assert verify_main([str(run_dir)]) == 0


def test_eval_run_verifies(run_dir: Path) -> None:
    assert train_main([*train_args(run_dir), "--eval"]) == 0
    assert verify_run(run_dir) == []


def test_modified_episodes_are_detected(run_dir: Path) -> None:
    path = run_dir / "episodes.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    assert "episodes.csv was modified after the run" in verify_run(run_dir)
    assert verify_main([str(run_dir)]) == 1


def test_mismatched_summary_is_detected_with_a_fresh_manifest(run_dir: Path) -> None:
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["mean_reward"] += 1.0
    path.write_text(json.dumps(summary), encoding="utf-8")
    write_manifest(run_dir)
    problems = verify_run(run_dir)
    assert len(problems) == 1
    assert problems[0].startswith("summary.json mean_reward")


def test_incomplete_run_is_detected(run_dir: Path) -> None:
    (run_dir / "checkpoints" / "latest.pt").unlink()
    assert "checkpoints/latest.pt is missing" in verify_run(run_dir)


def test_comparison_refuses_unverified_runs(run_dir: Path, tmp_path: Path) -> None:
    (run_dir / "manifest.json").unlink()
    output = tmp_path / "comparison"
    with pytest.raises(ValueError, match="--allow-unverified"):
        compare_runs([run_dir], output)
    assert not output.exists()
    result = compare_runs([run_dir], output, allow_unverified=True)
    entry = json.loads(result["registry"].read_text(encoding="utf-8"))[0]
    assert entry["verified"] is False


def test_registry_links_a_run_to_code_and_checkpoint(
    run_dir: Path, tmp_path: Path
) -> None:
    result = compare_runs([run_dir], tmp_path / "comparison")
    entry = json.loads(result["registry"].read_text(encoding="utf-8"))[0]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert entry["run_id"] == str(run_dir.resolve() / "episodes.csv")
    assert entry["code"] == manifest["code"]
    assert entry["checkpoint_sha256"] == manifest["files"]["checkpoints/latest.pt"]
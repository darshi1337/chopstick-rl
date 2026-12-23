from __future__ import annotations

from pathlib import Path

import pytest
from chopstick_rl.training.train import load_config

ROOT = Path(__file__).resolve().parents[3]
PUBLIC_CONFIGS = (
    "alphazero.yaml",
    "base.yaml",
    "dqn.yaml",
    "grpo.yaml",
    "pets.yaml",
    "ppo.yaml",
    "reinforce.yaml",
    "trpo.yaml",
)


@pytest.mark.parametrize("name", PUBLIC_CONFIGS)
def test_shipped_configs_load_and_validate(name: str) -> None:
    config = load_config(ROOT / "python" / "configs" / name)
    assert config["experiment"]["episodes"] > 0
    assert config["environment"]["control_mode"] in {"continuous", "discrete"}


def test_config_name_falls_back_to_packaged_configs() -> None:
    config = load_config("configs/ppo.yaml")
    assert config["algorithm"]["learning_rate"] > 0


def test_unknown_algorithm_key_reports_its_path(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("algorithm:\n  learnign_rate: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"algorithm\.learnign_rate"):
        load_config(path)


def test_unknown_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("algorithmn:\n  epochs: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="algorithmn"):
        load_config(path)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("algorithm:\n  learning_rate: fast\n", "algorithm.learning_rate"),
        ("environment:\n  unity_port: 70000\n", "environment.unity_port"),
        ("environment:\n  control_mode: sideways\n", "environment.control_mode"),
    ],
)
def test_invalid_values_fail_with_a_path(
    tmp_path: Path, contents: str, message: str
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)

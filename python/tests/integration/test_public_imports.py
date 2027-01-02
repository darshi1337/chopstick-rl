"""Exercise cold imports in both the source suite and the clean wheel job."""

import subprocess
import sys
import warnings
from importlib import import_module

EXPORTS = {
    "spaces": (
        "ACTION_SIZE",
        "CONTROL_MODES",
        "DISCRETE_ACTIONS",
        "OBSERVATION_SANITY_HIGH",
        "OBSERVATION_SANITY_LOW",
        "OBSERVATION_SIZE",
        "decode_discrete_action",
        "make_action_space",
        "make_observation_space",
    ),
    "rewards": (
        "ALL_REWARD_KEYS",
        "EXTRA_REWARD_KEYS",
        "REQUIRED_REWARD_KEYS",
        "compute_weighted_reward",
        "extract_reward_breakdown",
        "sum_reward_components",
    ),
    "wrappers": ("ClipContinuousAction", "EpisodeMetricsWrapper", "WeightedRewardWrapper"),
}


def _check_imports(first: str) -> None:
    import gymnasium as gym

    # A duplicate registration overwrites the same key, so counting registry keys misses it.
    env_id = "SuperHeavyCatch-v0"
    warnings.filterwarnings("error", message=f".*Overriding environment {env_id} ")
    import_module(first)
    spec = gym.spec(env_id)

    import chopstick

    for name, exports in EXPORTS.items():
        public = getattr(chopstick, name)
        direct = import_module(f"chopstick.{name}")
        assert public is direct, f"chopstick.{name} differs from the facade"
        assert name in chopstick.__all__, f"chopstick.__all__ lacks {name}"
        for export in (*exports, "API_VERSION"):
            assert export in direct.__all__, f"{direct.__name__}.__all__ lacks {export}"
            assert hasattr(direct, export), f"{direct.__name__} lacks {export}"

    from chopstick.rewards import extract_reward_breakdown
    from chopstick.spaces import make_action_space, make_observation_space
    from chopstick.wrappers import ClipContinuousAction, EpisodeMetricsWrapper

    assert make_action_space("continuous").shape == (8,)
    assert make_observation_space().shape == (36,)
    assert extract_reward_breakdown({"reward_progress": 1}) == {"reward_progress": 1.0}
    assert issubclass(ClipContinuousAction, gym.ActionWrapper)
    assert issubclass(EpisodeMetricsWrapper, gym.Wrapper)
    assert gym.spec(env_id) is spec, f"{env_id} registration changed"
    assert spec.entry_point == "chopstick_rl.environment.chopstick_env:ChopstickEnv"
    eager = [
        m
        for m in sys.modules
        if m.startswith("chopstick_rl.algorithms.") or m == "chopstick_rl.algorithms"
    ]
    assert not eager, f"Unexpected algorithm imports: {eager}"


def test_public_imports() -> None:
    for first in ("chopstick", "chopstick_rl", *(f"chopstick.{name}" for name in EXPORTS)):
        result = subprocess.run(
            [sys.executable, "-I", __file__, first],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, f"First import: {first}\n{result.stdout}{result.stderr}"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test_public_imports()
    else:
        _check_imports(sys.argv[1])

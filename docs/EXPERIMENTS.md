# Experiments and comparison methodology

The Phase 6-7 machinery is implemented: one training CLI, seven YAML configs,
resolved config and run metadata, checkpoints, episode CSVs, TensorBoard logs, a
PID baseline, comparison summaries and four Matplotlib figures. The full path is
exercised against the local mock in the test suite. Local Unity runs and mock
runs are not automatically published benchmark results; use the
[results and claims policy](RESULTS.md),
[benchmark protocol](BENCHMARK_PROTOCOL.md), and
[results index](results/index.yaml).

## Train your own agent

The bundled trainer is optional. If you bring your own RL algorithm, create the
environment with `chopstick.make("SuperHeavyCatch-v0", use_unity=True)` and run
your own rollout/update loop using the public API in [API.md](API.md). Start
`Training.unity` in Play mode and set the Unity host/port in your local config.
Use `--use-mock` only when you are testing the bundled trainer or your own mock
integration, not when reporting Unity results.

For reproducible experiments with the included algorithms, use the common CLI
below. External agents should record the same seeds, resolved environment
settings, Unity version, reward configuration and step counts so their results
can be compared honestly. See the
[deterministic reset and seed contract](ENVIRONMENT.md#deterministic-reset-and-seed-contract)
for what `reset(seed=...)` seeds in Python and Unity.

## Common training interface

One entry point handles all seven algorithms:

```bash
python -m chopstick_rl.training.train \
  --algorithm ppo \
  --config configs/ppo.yaml \
  --seed 1 \
  --output-dir ../../experiments/results/ppo_seed1
```

Supported flags:

| Flag | Meaning |
|---|---|
| `--algorithm` | `dqn`, `reinforce`, `grpo`, `trpo`, `ppo`, `pets` or `alphazero` |
| `--config` | Algorithm YAML, layered over `configs/base.yaml` |
| `--seed` | Base seed; episode `i` uses `seed + i` |
| `--episodes` | Override `experiment.episodes` |
| `--max-steps` | Override the per-episode algorithm step limit (and mock truncation) |
| `--checkpoint-every` | Override `experiment.checkpoint_every_episodes` |
| `--output-dir` | Run artifact directory |
| `--log-dir` | TensorBoard directory (default `<output-dir>/tensorboard`) |
| `--device` | `cpu`, `cuda` or `xpu`; availability is checked before training |
| `--resume` | Load `<output-dir>/checkpoints/latest.pt` |
| `--eval` | Load the checkpoint and run a **non-updating** evaluation |
| `--eval-deterministic` / `--no-eval-deterministic` | Deterministic evaluation actions (default true) |
| `--use-mock` | Local reference bridge; smoke tests only |

DQN and AlphaZero require `environment.control_mode: discrete`. Their shipped
configs set it. The trainer also checks the algorithm's declared action-space
type against the resolved environment and fails loudly on a mismatch.

Hyperparameters live in YAML, never hardcoded in the algorithm modules.
Configs are validated when loaded: unknown sections or keys, wrong types, and
invalid ports or control modes fail with the full path (for example,
`algorithm.learnign_rate`). Installed wheels include the public YAML configs,
and `load_config("configs/ppo.yaml")` also resolves them from the package when
the current directory does not contain that path. Machine-specific
`local*.yaml` files are never included in the wheel.

## Hyperparameter sweeps

The sweep runner expands an explicit grid over one algorithm config and runs the
trainer once per point, one process at a time. From `python/`:

```bash
printf 'algorithm:\n  learning_rate: [0.0003, 0.001]\n  gamma: [0.99, 0.999]\n' > /tmp/grid.yaml
python -m chopstick_rl.training.sweep \
  --algorithm reinforce --config configs/reinforce.yaml --grid /tmp/grid.yaml \
  --replicates 3 --output-dir ../experiments/results/reinforce_sweep --dry-run
```

`--dry-run` prints every run with its seed block, resolved config, config hash
and output directory, and writes nothing. Remove it to train. Before the first
run starts, the whole grid is checked: only hyperparameters the algorithm reads
may be swept, duplicate configurations are rejected, and `--output-dir` must be
new or empty.

Each run owns `episodes` consecutive seeds starting at `--base-seed` (default
1000), so no two runs share a training seed. This also means configurations are
not compared on identical seeds: use a sweep to choose candidates, then follow
the [benchmark protocol](BENCHMARK_PROTOCOL.md) for any comparison you report.
Keep the seed range clear of your held-out evaluation block.

| File | Contents |
|---|---|
| `sweep_manifest.json` | Grid and every planned run with its status |
| `sweep_runs.csv` | One row per run, including failed ones |
| `sweep_summary.csv` | One row per configuration, with planned, completed and failed counts |
| `<run>/sweep_run.json` | The grid and this run's entry, written even if training fails |
| `<run>/train.log` | Trainer output |

A failed run does not stop the sweep; the command exits 1 at the end. This covers
a trainer that exits with an error, one that cannot be launched, and one that runs
longer than `--run-timeout` seconds (default 86400, 24 hours), which is killed.
Raise the limit if your runs are longer. The reason for a timeout or launch error
is in the `error` field of the manifests and `sweep_runs.csv`; for other failures
see `train.log`. Ctrl-C still stops the whole sweep. Statistics
in `sweep_summary.csv` cover completed runs only, so read them together with
`failed_runs`. Nothing is ranked or dropped. When passing runs to the comparison
CLI, pass one configuration at a time: it groups by algorithm, so mixed
configurations would be averaged as if they were seeds. Sweep rows are training
episodes, and with `--use-mock` they are `smoke` evidence under the
[results policy](RESULTS.md).

## Multi-worker runs

Parallel workers use consecutive UDP ports and distinct seeds. Generate and
validate the plan before starting Unity instances:

```bash
python -m chopstick_rl.training.workers \
  --workers 4 --base-port 55001 --base-seed 42 --output-root ../experiments/results
```

The plan assigns ports `55001`-`55004`, seeds `42`-`45` and one output directory
per worker. Duplicate host/port pairs, duplicate seeds and duplicate output
directories are rejected. Start one Unity instance per port; the Python side can
then use `WorkerPool` from `chopstick_rl.training.workers` or construct
`ChopstickEnv` with an explicit `BridgeConfig` for each worker.

Every run remains keyed by worker and seed. Aggregate across all assigned
workers; never select the best worker or seed after the fact.

## Configuration layering

`configs/base.yaml` holds shared environment, physics, logging and seeding
settings. Each algorithm config overrides only what it needs. The run directory
contains the fully resolved values together with provenance:

```
experiments/results/<algorithm>_seed<N>/
├── config.yaml              # fully resolved configuration
├── run_metadata.json        # versions, seed, device, git revision, config hash, timing
├── manifest.json            # SHA-256 hashes, code revision, environment
├── checkpoints/latest.pt
├── tensorboard/
├── episodes.csv
└── summary.json
```

### Where artifacts may be written

`--output-dir` and `--log-dir` (and `compare --output-dir`) choose the approved
directory. It may be absolute, relative, use `..`, sit outside the repository, or
be a symlink, for example to a larger disk. `--log-dir` may point outside
`--output-dir`, but it may not be the output directory itself, `checkpoints/`
or anything inside it, or a run artifact file.

TensorBoard event files are created exclusively under a new name, so a symlink or
hard link already in the log directory is never written through. A run fails if
the name it picked is taken.

`BaseAgent.save()` and the plot functions have no approved directory, so they
reject a symlink anywhere in the destination path. Resolve the path first if you
call them on a symlinked directory (on macOS this includes `/tmp`).

Inside that directory the tools do not follow symlinks. A run stops before
creating or changing anything if `checkpoints/`, the default `tensorboard/` or
an artifact file is a symlink, or if a path has the wrong type (a file where a
directory is needed, or the reverse). Existing artifact files are still
overwritten, but they are replaced atomically, so another hard link to the old
file keeps its contents. `--eval` only reads the checkpoint, so `latest.pt` may
be a symlink there.

These checks do not protect a directory that another user can modify while a run
is in progress. On a shared machine, use a directory only you can write to.

`run_metadata.json` records the resolved-config SHA-256, start/finish times,
wall-clock duration, Python/platform versions, package versions, requested and
resolved device, Unity/mock mode, git commit/branch/dirty flag (when available),
and separate real/model/search step totals. `summary.json` is the compact
machine-readable result for scripts and comparison tables.

## Metrics

| Metric | Source | Purpose |
|---|---|---|
| Catch success rate | `info["catch_success"]` | Primary task performance |
| Average episode return | env reward | Overall learning |
| Sample efficiency | step counters | Learning speed |
| Training time | wall clock | Computational cost |
| Fuel consumption | `info["fuel_used"]` | Control efficiency |
| Position error | `info["position_error"]` | Alignment accuracy |
| Catch relative velocity | `info["relative_velocity"]` | Safety |
| Generalization score | held-out seeds/wind | Robustness |

`episodes.csv` has at least `episode`, `algorithm`, `seed`, `base_seed`,
`episode_reward`, `steps`, `catch_success`, `fuel_used`, `position_error`,
`relative_velocity`, `model_steps` and `search_steps`.

## Sample accounting (mandatory)

Three counters are logged separately and never merged:

| Counter | Increment when |
|---|---|
| `real_env_steps` | A command is sent to Unity and a response is received |
| `model_sim_steps` | PETS imagined a transition inside its learned model |
| `search_sim_steps` | AlphaZero MCTS simulated a transition; GRPO group rollouts remain real steps |

Sample-efficiency figures must state which counter they use. A PETS result with
10k real steps and 10M model steps is *not* directly comparable to PPO at 10k
real steps; both curves are plotted with real steps on the x-axis and compute
cost shown separately.

## Comparison CLI

After two or more runs exist, build the cross-algorithm artifacts:

```bash
python -m chopstick_rl.evaluation.compare \
  --runs ../experiments/results/ppo_seed1 \
         ../experiments/results/ppo_seed2 \
         ../experiments/results/dqn_seed1 \
  --output-dir ../experiments/results/comparison
```

The comparison directory contains:

- `comparison_episodes.csv` — all loaded episode rows;
- `comparison_summary.csv` and `comparison_summary.json` — seed/run-level
  per-algorithm means, standard deviations, min–max ranges, 95% Student-t
  confidence-interval half-widths, seed counts, and step totals;
- `reward_vs_steps.png` — across-seed mean episode reward against real steps
  (with shaded `± 1 std` band when `seeds >= 2`);
- `success_vs_steps.png` — across-seed rolling catch-success rate against real
  steps (with shaded `± 1 std` band when `seeds >= 2`);
- `catch_accuracy.png` — position-error and relative-velocity distributions;
- `algorithm_summary.png` — mean reward and success rate.

The non-RL PID baseline is optional and is evaluated on the same environment:

```bash
python -m chopstick_rl.evaluation.compare \
  --runs ../experiments/results/ppo_seed1 \
  --output-dir ../experiments/results/comparison_with_pid \
  --include-pid --pid-episodes 5 --pid-seed 1000
```

Add `--pid-use-mock` only for a local smoke test. The PID controller is a
reference for control performance and sample cost, not an RL algorithm. Every
figure must include all available seeds and the baseline; no figure may show
only the best run.

## Statistical protocol

See [docs/BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for the full
reproducible seed-block, held-out evaluation, PID baseline, and uncertainty
protocol, and [docs/RESULTS.md](RESULTS.md) for publication evidence levels.

- At least 3 seeds per algorithm for comparisons; 5 preferred for final results.
- Report mean ± standard deviation (or min/max bands) across seeds.
- Identical seed sets across algorithms, identical initial-state distribution.
- Hold out a fixed set of evaluation seeds never used during training.
- Report hardware (CPU/GPU model) and wall-clock duration for every run.

## Evaluation mode

Checkpoints store network weights and the real/model/search step counters, not
the replay or rollout buffers. A resumed off-policy or model-based run refills
its buffer; its warm-up gates use the restored step counter so a trained learned
model is still used for planning.

`--eval` loads `<output-dir>/checkpoints/latest.pt`, runs the configured number
of episodes and never calls `run_episode()` or any optimizer. Greedy DQN, zero-
noise Gaussian policies and no root Dirichlet noise in MCTS are selected by the
deterministic flag. The checkpoint hash is unchanged, `summary.json` records
`"mode": "eval"`, and evaluation rows are written to `episodes.csv` without
overwriting the checkpoint. Training and evaluation settings are never mixed in
the same metric table.

## Validity checks before publishing a comparison

1. Unity bridge integration tests pass.
2. Seeded resets reproduce initial observations.
3. Reward components sum to the returned reward.
4. Catches satisfy every `CatchValidator` condition.
5. Step counters are consistent with the logged number of `step()` calls.
6. All algorithms were trained on the same environment version.

The Python-side checks for 1-5 run against the mock bridge in `pytest`. The
Unity-editor round-trip in step 1 and any published Unity training results
require the Unity machine and the evidence procedure in
[BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md); see
[Project status](../README.md#project-status).

## Run manifests and verification

Each completed run writes `manifest.json` with SHA-256 hashes of `config.yaml`,
`episodes.csv`, `summary.json`, `run_metadata.json` and the checkpoints, plus the
git revision and environment description. Check a run with:

```bash
python -m chopstick_rl.evaluation.verify_run ../experiments/results/ppo_seed1
```

It reports missing or modified files and a `summary.json` that disagrees with
`episodes.csv` (episode count, step counters, mean reward and success rate).

The comparison CLI verifies every run and refuses unverified ones, including runs
made before manifests existed. Pass `--allow-unverified` to include them. It
writes `registry.json`, which maps each `run_id` in `comparison_episodes.csv` to
its manifest hash, code revision and checkpoint hash.

A manifest detects accidental changes. It is not a signature: anyone who can edit
a run can also regenerate its manifest.

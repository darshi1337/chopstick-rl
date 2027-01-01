# Troubleshooting

## CI waiting for approval on a fork

A fork PR can show `action_required` before a job has run. Open **Checks** on
the PR and follow **Details** to the run in **Actions**. Compare the commit
and run attempt with the latest change on your PR. If GitHub says a workflow
needs approval, leave a link to that run for a maintainer. Pushing an empty
commit will not grant permission.

A maintainer with write access can open **Files changed** and review the
workflow and any scripts it runs. If the change is safe to run, return to
**Conversation**, find the waiting workflows and select **Approve workflows
to run**. Follow progress in **Actions**. This approves execution only. The
PR still needs review and passing required checks.

| What you see | What to do |
| --- | --- |
| An older run failed but the latest attempt passed | Check the required rows in the PR merge box for the current revision. Leave the old run alone. |
| A job ran and failed on the current revision | Read the first failing step. Fix a repeatable failure. For a transient runner problem, a maintainer can choose **Re-run failed jobs** on that run. |
| A required check is missing or still expected | Compare its name with the workflow jobs and check the event and path filters. Ask a maintainer to check the branch rules if no matching job started. |

A rerun repeats a previous attempt on the same revision. It cannot approve a
waiting fork workflow. Share the PR link, run link and failing step name.
Keep tokens and private logs out of the thread.

[GitHub's fork approval guide](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/approve-runs-from-forks)

## Python environment

### `uv sync` reports the wrong Python version

```bash
uv python install 3.12.14
uv sync --project python
```

The project supports Python 3.11 and 3.12 in `python/pyproject.toml` and pins
`3.12.14` in `python/.python-version`. Python 3.10 and Python 3.13+ are not
supported.

### `--device cuda` fails with "torch.cuda.is_available() is False"

The locked PyTorch build is CPU-only. Use the default `--device cpu`, or install
a CUDA build of PyTorch in a separate environment. Do not change `uv.lock` just
to run on one machine.

### `--device xpu` fails

The CPU environment has no Intel XPU support. Run
`scripts/setup_xpu_env.ps1`, use the separate XPU environment, and do not run
`uv sync` on it. `uv sync` would replace the XPU build with the CPU build.

If an older XPU environment reports Python 3.10, it predates the project's
Python 3.11-3.12 requirement. `uv venv` will not overwrite it: remove or rename
`%USERPROFILE%\chopstick-xpu-venv`, then rerun the setup script (it requests
Python 3.12.14). The environment can still run the current source and tests
without reinstalling, but a fresh environment is required for future installs.

### `libcrypt.so.1` is missing on Fedora

Fedora 45 does not ship `libcrypt.so.1` by default. Install the compatibility
package (`libxcrypt-compat` on Fedora), then run `uv sync --project python`
again. Do not delete `python/.venv` before you save any local fix.

## Unity

### The bridge check times out

1. Open `unity/Chopstick/Assets/Scenes/Training.unity`.
2. Enter Play mode.
3. Check that the Unity console shows the bridge listening on the expected port.
4. Run `python/.venv/bin/python scripts/check_bridge.py --host <unity-ip> --port 55002`.
5. Allow UDP port 55002 through the firewall on the Unity machine.

`check_bridge.py` reads `python/configs/local_remote.yaml` when that file
exists. Pass `--host` and `--port` to override the file.

The bridge has no authentication. Use a trusted LAN and do not expose the port
to the internet.

### The project does not compile

Use Unity **6000.3.29f1**. Open the `unity/Chopstick` folder, not its parent.
Wait for the first import to finish. Read the first error in the Console, not
the last one. A missing `.meta` file or a package version mismatch is the usual
cause.

### A scene is empty or has pink materials

Run the editor menus in order:

1. **Chopstick > 1. Setup Materials**
2. **Chopstick > 2. Build Training Scene** or **Build Visualization Scene**

The generated scenes and materials are committed. Rebuild them only when the
builder changes or an asset reference is lost.

### Training uses the wrong Unity host

Check `python/configs/local_remote.yaml`. It is ignored by git, so each machine
can use a different host. If the file is absent, the base config uses
`127.0.0.1`.

## Blender and assets

### `verify_assets.py` cannot find Blender

Pass the binary explicitly:

```bash
python/.venv/bin/python scripts/verify_assets.py --blender /path/to/blender
```

Or set `CHOPSTICK_BLENDER`. The script runs Blender in background mode.

### The FBX check fails after a model change

Rebuild the assets, then verify them:

```bash
python/.venv/bin/python scripts/build_assets.py --blender /path/to/blender
python/.venv/bin/python scripts/verify_assets.py
```

The verifier checks named parts, not only file size. A renamed object can pass
the Blender build and still fail the Unity import.

## Training your own agent

### Unity does not respond to your agent

Confirm that `Training.unity` is in Play mode and that the Unity console shows
the bridge listening on the configured port. Check `environment.unity_host` and
`environment.unity_port` in your local config; the default is `127.0.0.1:55002`.
Run `scripts/check_bridge.py` before starting a long training run. The bridge is
unauthenticated UDP, so use a trusted network.

### Your agent is using the mock instead of Unity

Pass `use_unity=True` (the default) to `chopstick.make`. `use_unity=False` is
only for fast API and training-loop smoke tests; its results are not Unity
physics results.

### Your reward or learning curve looks incorrectly scaled

Unity has already applied `EpisodeConfig.rewardScale` to the returned reward and
component diagnostics. Check whether your agent applies another reward scale.
Also inspect `info["termination_reason"]`, `info["catch_success"]`, and the
reward components instead of relying on episode return alone.

### Your agent cannot see the simulation

Python currently receives numerical observations, not RGB frames. Use the Unity
window for visualization and the 36-float observation vector for learning.

## Training and experiments

### Config validation rejects a local file

Unknown keys now fail instead of being silently ignored. If an older local config
contains `algorithmn`, rename it to `algorithm`; also check for typos such as
`learnign_rate`. The error message includes the full key path.

### A mock run is fast but the policy is bad

A mock run is a smoke test. It proves the training loop, checkpointing and
logging work. It does not prove the policy learned the Unity task. Use a live
Unity run for real results.

### Checkpoints or CSVs are missing

Pass `--output-dir` and check that the path is writable. Run artifacts under
`runs/` and `experiments/results/` are ignored by git on purpose.

### Results look different between machines

Check the seed, the Python version, the PyTorch build, the Unity version and the
device. CPU and GPU math can differ. Report the full environment with the result.

## Repository automation

### A `pull_request_target` workflow fails at startup with no jobs

Public repositories block `pull_request_target` by default. Open **Settings >
Actions > Policies** and check that an active policy allows the event for the
workflow file. CHOPSTICK has a policy for `labeler.yml`, `star-gate.yml` and
`welcome.yml`. A blocked run creates no job log, so the run page annotation is
the only clue.

### Changelog Sync or Contributors Sync skips with a notice

The `SYNC_TOKEN` secret is missing. Create a fine-grained PAT with Contents and
Pull requests write access for this repository, then add it under **Settings >
Secrets and variables > Actions**. The workflows skip on purpose so forks and
fresh clones do not fail. The star gate also uses this token to read the
restricted stargazer list. Without it, the gate falls back to the author's
public starred list, which is empty for a private profile.

### The star gate is red on a pull request

The PR author has not starred the repository. The check reads the repository's
stargazer list with `SYNC_TOKEN`, so a private profile still passes. If the
star is missing, star the repository, then push a commit or close and reopen
the PR. Bot accounts are exempt. This is a policy check, not a test failure.

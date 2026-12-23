# Getting Help with CHOPSTICK

## Training your own RL agent

Start with the [README quickstart](README.md#train-your-own-rl-agent), the
[API guide](docs/API.md), and the [custom-agent example](python/examples/custom_agent.py).
You can use any Gymnasium-compatible agent; the bundled learners are optional.
When asking for help, include your Python/Unity versions, Unity host and port,
action/observation shapes, and the `termination_reason` or reward diagnostics
from the failing episode.

## Questions about setup or use

Open a [Q&A discussion](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a).
Setup, Unity import problems, CPU/GPU questions and anything that is not a bug
yet belong there. You will get an answer faster than by opening an issue.

Read the relevant guide first:

- [README](README.md) for the project overview and documentation map
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for setup, the repository map and test layers
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the Unity/Python design
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for the observation and action contract
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for common failures

## Bugs and feature requests

Use the [issue templates](https://github.com/darshi1337/chopstick-rl/issues/new/choose).
The bug form tells you what to include. Include the command you ran and the
smallest reproduction you can.

## Security vulnerabilities

Do not open a public issue. Follow [SECURITY.md](SECURITY.md) and report
privately.

## Response time

One person maintains CHOPSTICK in spare time. Expect a first reply within about
one week. Issues labeled `first-timers-only` and `good first issue` get priority
triage so new contributors are not left waiting.

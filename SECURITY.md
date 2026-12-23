# Security Policy

## Reporting a Vulnerability

**Do not open a public issue for a security or privacy vulnerability.**

Report it privately. Either channel works:

- Use GitHub [private vulnerability reporting](https://github.com/darshi1337/chopstick-rl/security/advisories/new)
  (Security tab, then "Report a vulnerability"). We prefer this channel.
- Send email to **annupamp1337@gmail.com**.

One person maintains CHOPSTICK in spare time. Expect a first reply within about
one week, not within hours. You will get an acknowledgement. We will assess
whether the report is reproducible and give a fix timeline.

If you want credit in the release notes and the advisory, say so. Tell us the
name to use.

## What Counts

CHOPSTICK is an open environment for training custom RL agents. It has a Python
training stack, a Unity simulation and generated Blender assets. The Unity bridge
uses plain JSON over UDP with no authentication. This is a trust boundary, not a
bug: external users should run Unity and their trainer on a trusted network and
do not expose the bridge port to the internet.

Examples of reports that count:

- A committed credential, token or private key.
- A malicious Unity asset, scene, prefab, editor script or package that runs
  code when a contributor opens the project.
- A dependency in `python/uv.lock` that is vulnerable in a way this project
  actually uses.
- Path traversal, unsafe archive extraction, or arbitrary file write in
  `scripts/` or the Python package.
- A training or evaluation path that writes outside the configured output
  directory, or that loads untrusted data as executable code.
- A mismatch between the documented network behavior and the code. This
  includes the UDP bridge, the Unity host/port config and any download step in
  the asset pipeline.

Please report a documentation mismatch even if nothing is exploitable yet.
Drift between the docs and the code becomes a real problem later.

## What Does Not Count

- Model output quality. A trained policy that crashes, misses the catch, or
  produces nonsense is a research result, not a vulnerability.
- Training that does not converge, slow training, or high CPU/GPU use.
- Physics inaccuracy, visual bugs or a scene that does not look correct.
- Vulnerabilities in Unity, Blender, PyTorch, NumPy or another upstream project,
  unless this repository uses the project in an unsafe way. Report those
  upstream first.
- An attack that needs local access, an unlocked machine or control of the
  user's own network.
- Automated scanner output with no working proof of concept.
- The unauthenticated UDP bridge being reachable when you bind it to a public
  interface. That is the documented design. See the trust-boundary note above.

## Supported Versions

CHOPSTICK is pre-1.0. Only the `main` branch gets fixes. There is no supported
release line yet.

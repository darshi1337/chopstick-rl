# Optional RGB camera feasibility (#83)

## Decision

Keep RGB capture external to the public environment for now. The current
36-float observation and one-request/one-response UDP bridge remain unchanged.
An opt-in camera feed needs a separate, framed transport and an end-to-end Unity
measurement before it can be offered as a supported observation mode.

## Current path and synchronization

`ChopstickBridge.ProcessIncoming` performs one manual physics step and sends a
JSON datagram containing `episode_id`, `step_index`, and the numerical
observation. `UnityBridge._validate` checks the version and indexes. This is a
good synchronization boundary for a future camera: capture must occur after
`simulation.Step`, then carry the same episode and step indexes as the numerical
response. A frame from the ordinary Unity window render loop can be older or
newer than that step, so it cannot be labeled with the step index without an
explicit capture barrier. Reset frames need the same rule at step zero.

The camera would have its own versioned metadata (`camera_version`, encoding,
width, height, episode ID, step index). It must be opt-in; no camera work should
run for the default numerical environment. A missing or late frame should be
reported explicitly, never silently paired with a later observation.

## Encoding and transport prototype

`scripts/benchmark_camera_transport.py` creates a deterministic textured RGB
image, encodes it as JPEG at quality 75 using Pillow, wraps it in a versioned
JSON/base64 payload, and sends it through a local UDP socket. Run it with:

```bash
python -m pip install pillow
python scripts/benchmark_camera_transport.py --samples 100
```

Results on macOS, Python 3.9.12, Pillow 11.3.0, 100 samples (medians):

| Size | Raw RGB | JPEG | JSON/base64 | Encode | UDP loopback |
| --- | ---: | ---: | ---: | ---: | --- |
| 160×90 | 43,200 B | 6,688 B | 9,026 B | 0.04 ms | 0.03 ms |
| 320×180 | 172,800 B | 24,259 B | 32,455 B | 0.11 ms | `Message too long` |
| 640×360 | 691,200 B | 93,981 B | 125,415 B | 0.44 ms | Exceeds one UDP datagram |

These are synthetic images and Python encoding times, not Unity `RenderTexture`
capture times or real environment step latency. JPEG size depends strongly on
scene detail. Even the 160×90 datagram is larger than a typical Ethernet MTU,
so a remote path may fragment or drop it. The 320×180 payload failed on the
tested local socket despite being below the theoretical UDP payload maximum.
At 100 frames/s, JSON/base64 would require roughly 0.9, 3.2, or 12.5 MB/s for
these samples before protocol overhead. A frame attached to every numerical
step would also add capture and compression time to the 0.01 s physics-step
budget. The local loopback time does not include that work.

## Supported platforms and next gate

The existing numerical bridge supports the platforms documented in the API.
The prototype above was measured only on macOS localhost. Linux, Windows,
remote networks, headless Unity builds, and Unity camera capture are untested;
there is no supported Python RGB feed yet.

To reconsider shipping, first prototype a Unity camera on the main thread with
an explicit post-step capture barrier and measure capture, encode, and delivery
latency against a numerical-only run. Use a separate length-framed reliable
channel for image bytes, with a bounded queue and a documented policy for
dropped/late frames. Verify matching episode/step IDs, reset behavior, and
disabled-mode overhead on Unity's supported platforms. Add an opt-in, versioned
Python API only after those measurements show an acceptable step-rate cost.

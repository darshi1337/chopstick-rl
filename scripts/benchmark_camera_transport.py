"""Measure candidate RGB payload sizes and local UDP transport costs.

This is a transport prototype, not a Unity rendering benchmark. Pillow is
optional and used only by this script: ``python -m pip install pillow``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import statistics
import time

from PIL import Image


def make_frame(width: int, height: int) -> Image.Image:
    """Produce a deterministic textured frame without reading project assets."""
    pixels = bytes(
        component
        for y in range(height)
        for x in range(width)
        for component in ((x * 13 + y * 7) % 256, (x * 3 ^ y * 11) % 256, (x + y * 17) % 256)
    )
    return Image.frombytes("RGB", (width, height), pixels)


def measure(width: int, height: int, samples: int) -> None:
    frame = make_frame(width, height)
    encode_ms: list[float] = []
    encoded = b""
    for _ in range(samples):
        output = io.BytesIO()
        start = time.perf_counter_ns()
        frame.save(output, format="JPEG", quality=75)
        encoded = output.getvalue()
        encode_ms.append((time.perf_counter_ns() - start) / 1_000_000)

    payload = json.dumps(
        {
            "camera": {
                "version": 1,
                "episode_id": 1,
                "step_index": 1,
                "encoding": "jpeg",
                "width": width,
                "height": height,
                "data": base64.b64encode(encoded).decode("ascii"),
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")

    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(1.0)
    roundtrip_ms: list[float] = []
    transport_error = ""
    try:
        if len(payload) <= 65507:
            for _ in range(samples):
                start = time.perf_counter_ns()
                try:
                    sender.sendto(payload, receiver.getsockname())
                except OSError as exc:
                    transport_error = str(exc)
                    break
                data, _ = receiver.recvfrom(65535)
                roundtrip_ms.append((time.perf_counter_ns() - start) / 1_000_000)
                if data != payload:
                    raise RuntimeError("local UDP payload changed")
    finally:
        receiver.close()
        sender.close()

    print(
        f"{width}x{height}: raw={width * height * 3} B, jpeg={len(encoded)} B, "
        f"json+base64={len(payload)} B, "
        f"encode_median={statistics.median(encode_ms):.2f} ms, "
        f"loopback_median={statistics.median(roundtrip_ms):.2f} ms"
        if roundtrip_ms
        else f"{width}x{height}: raw={width * height * 3} B, jpeg={len(encoded)} B, "
        f"json+base64={len(payload)} B, "
        f"encode_median={statistics.median(encode_ms):.2f} ms, "
        f"transport_error={transport_error or 'exceeds UDP limit'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    for dimensions in ((160, 90), (320, 180), (640, 360)):
        measure(*dimensions, args.samples)

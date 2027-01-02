#!/usr/bin/env python3
"""Write or verify the SHA-256 manifest of the release artifacts.

    python/.venv/Scripts/python.exe scripts/release_checksums.py write python/dist
    python/.venv/Scripts/python.exe scripts/release_checksums.py verify python/dist

A release holds one wheel, one sdist and ``SHA256SUMS``. Both commands fail when
an artifact is missing or unexpected. The release workflow passes ``--tag`` so a
tag that does not match the package version fails too.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
# The format that `sha256sum --check` and `shasum -a 256 --check` read.
LINE = re.compile(r"([0-9a-f]{64})  (\S+)")


def project_version(pyproject: Path = ROOT / "python" / "pyproject.toml") -> str:
    """Return the package version the release is built from."""
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def expected_artifacts(version: str) -> set[str]:
    """Return the file names a release of ``version`` must contain."""
    return {f"chopstick_rl-{version}-py3-none-any.whl", f"chopstick_rl-{version}.tar.gz"}


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_names(found: set[str], expected: set[str], where: str) -> list[str]:
    """Describe every difference between the found and the expected names."""
    return [f"missing from {where}: {name}" for name in sorted(expected - found)] + [
        f"unexpected in {where}: {name}" for name in sorted(found - expected)
    ]


def files_in(dist: Path) -> set[str]:
    """List the release files. uv adds a .gitignore, which is never uploaded."""
    return {path.name for path in dist.iterdir() if not path.name.startswith(".")}


def write(dist: Path, version: str) -> list[str]:
    """Write the manifest, or return the problems that prevent it."""
    expected = expected_artifacts(version)
    problems = check_names(files_in(dist) - {MANIFEST}, expected, str(dist))
    if not problems:
        lines = [f"{sha256(dist / name)}  {name}\n" for name in sorted(expected)]
        (dist / MANIFEST).write_text("".join(lines), encoding="utf-8", newline="\n")
    return problems


def verify(dist: Path, version: str) -> list[str]:
    """Return every mismatch between the manifest, the files and the version."""
    expected = expected_artifacts(version)
    found = files_in(dist)
    problems = check_names(found, expected | {MANIFEST}, str(dist))
    if MANIFEST not in found:
        return problems

    digests: dict[str, str] = {}
    for line in (dist / MANIFEST).read_text(encoding="utf-8").splitlines():
        match = LINE.fullmatch(line)
        if match is None:
            problems.append(f"malformed line in {MANIFEST}: {line!r}")
        elif match[2] in digests:
            problems.append(f"duplicate entry in {MANIFEST}: {match[2]}")
        else:
            digests[match[2]] = match[1]

    problems += check_names(set(digests), expected, MANIFEST)
    for name in sorted(expected & found & set(digests)):
        actual = sha256(dist / name)
        if actual != digests[name]:
            problems.append(f"checksum mismatch: {name}: {MANIFEST} {digests[name]}, file {actual}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Return 0 when the manifest was written or matches, 1 otherwise."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("write", "verify"))
    parser.add_argument("dist", type=Path, help="directory that holds the release artifacts")
    parser.add_argument("--tag", help="release tag, which must be v<package version>")
    args = parser.parse_args(argv)

    version = project_version()
    if args.tag is not None and args.tag != f"v{version}":
        problems = [f"tag {args.tag} does not match package version {version}"]
    elif not args.dist.is_dir():
        problems = [f"not a directory: {args.dist}"]
    else:
        problems = (write if args.command == "write" else verify)(args.dist, version)

    if problems:
        print("FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print((args.dist / MANIFEST).read_text(encoding="utf-8"), end="")
    print(f"{MANIFEST} {'written' if args.command == 'write' else 'verified'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

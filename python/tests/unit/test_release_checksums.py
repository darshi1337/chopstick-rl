"""The release manifest covers every artifact and rejects anything else."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "release_checksums", ROOT / "scripts" / "release_checksums.py"
)
assert SPEC is not None and SPEC.loader is not None
release_checksums = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_checksums)

VERSION = release_checksums.project_version()
WHEEL = f"chopstick_rl-{VERSION}-py3-none-any.whl"
SDIST = f"chopstick_rl-{VERSION}.tar.gz"


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    """A build directory with a manifest, as the build job uploads it."""
    (tmp_path / WHEEL).write_bytes(b"wheel")
    (tmp_path / SDIST).write_bytes(b"sdist")
    (tmp_path / ".gitignore").write_text("*", encoding="utf-8")
    assert release_checksums.main(["write", str(tmp_path)]) == 0
    return tmp_path


def assert_rejected(dist: Path, message: str, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert release_checksums.main(["verify", str(dist)]) == 1
    assert message in capsys.readouterr().out


def test_manifest_uses_the_sha256sum_format(dist: Path) -> None:
    wheel, sdist = (hashlib.sha256(data).hexdigest() for data in (b"wheel", b"sdist"))
    expected = f"{wheel}  {WHEEL}\n{sdist}  {SDIST}\n"
    assert (dist / "SHA256SUMS").read_bytes() == expected.encode()


def test_untouched_artifacts_pass(dist: Path) -> None:
    assert release_checksums.main(["verify", str(dist), "--tag", f"v{VERSION}"]) == 0


@pytest.mark.parametrize("name", [WHEEL, SDIST])
def test_changed_artifact_is_rejected(
    dist: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (dist / name).write_bytes(b"changed")
    assert_rejected(dist, f"checksum mismatch: {name}", capsys)


@pytest.mark.parametrize("name", [WHEEL, SDIST, "SHA256SUMS"])
def test_missing_file_is_rejected(
    dist: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    (dist / name).unlink()
    assert_rejected(dist, f"missing from {dist}: {name}", capsys)


def test_file_outside_the_manifest_is_rejected(
    dist: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (dist / "extra.zip").write_bytes(b"extra")
    assert_rejected(dist, f"unexpected in {dist}: extra.zip", capsys)


def test_artifact_left_out_of_the_manifest_is_rejected(
    dist: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = dist / "SHA256SUMS"
    manifest.write_text(manifest.read_text(encoding="utf-8").splitlines()[0], encoding="utf-8")
    assert_rejected(dist, f"missing from SHA256SUMS: {SDIST}", capsys)


def test_bad_manifest_lines_are_rejected(dist: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = dist / "SHA256SUMS"
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text(original + "not a checksum\n", encoding="utf-8")
    assert_rejected(dist, "malformed line in SHA256SUMS: 'not a checksum'", capsys)
    manifest.write_text(original + original.splitlines()[0], encoding="utf-8")
    assert_rejected(dist, f"duplicate entry in SHA256SUMS: {WHEEL}", capsys)


def test_manifest_is_not_written_for_an_incomplete_build(tmp_path: Path) -> None:
    (tmp_path / WHEEL).write_bytes(b"wheel")
    assert release_checksums.main(["write", str(tmp_path)]) == 1
    assert not (tmp_path / "SHA256SUMS").exists()


@pytest.mark.parametrize("command", ["write", "verify"])
def test_tag_must_match_the_package_version(
    dist: Path, command: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert release_checksums.main([command, str(dist), "--tag", "v999.0.0"]) == 1
    assert f"tag v999.0.0 does not match package version {VERSION}" in capsys.readouterr().out

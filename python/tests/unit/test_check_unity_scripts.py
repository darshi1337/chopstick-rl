"""Editor discovery and argument handling of scripts/check_unity.sh and .ps1.

Both scripts run against a fake editor that only records how it was called. Each
test works on copies in a temporary folder, so none of them can start Unity or
write into the real project.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
WINDOWS = sys.platform == "win32"

# No Unity release has this version, so a Hub install on this machine never matches.
VERSION = "6000.0.0f0-fake"

# The scripts also look here, whatever the version is.
SHARED_EDITORS = [Path("/opt/unity/Editor/Unity"), Path("/usr/bin/unity-editor")]

FAKE_EDITOR = """\
import json, os, sys

with open(os.environ["FAKE_UNITY_CALLS"], "a", encoding="utf-8") as calls:
    calls.write(json.dumps({"editor": sys.argv[1], "args": sys.argv[2:]}) + "\\n")
log = os.environ.get("FAKE_UNITY_LOG")
if log:
    with open(sys.argv[sys.argv.index("-logFile") + 1], "w", encoding="utf-8") as file:
        file.write(log)
sys.exit(int(os.environ.get("FAKE_UNITY_EXIT", "0")))
"""


def find_bash() -> str | None:
    bash = shutil.which("bash")
    if bash and WINDOWS:
        # These start WSL, which sees neither the temporary folder nor the environment.
        wsl = (os.environ.get("SYSTEMROOT", r"C:\Windows").lower(), "windowsapps")
        if any(part in bash.lower() for part in wsl):
            return None
    return bash


def find_powershell() -> str | None:
    return shutil.which("pwsh") or (shutil.which("powershell") if WINDOWS else None)


# What each option is called in Bash and in PowerShell.
OPTIONS = {
    "unity": ("--unity-path", "-UnityPath"),
    "project": ("--project-path", "-ProjectPath"),
    "logs": ("--log-dir", "-LogDir"),
    "platform": ("--test-platform", "-TestPlatform"),
    "skip_tests": ("--skip-tests", "-SkipTests"),
}


@dataclass
class Script:
    """One of the two scripts, in a temporary repository of its own."""

    name: str
    shell: str
    root: Path

    def __post_init__(self) -> None:
        self.calls_file = self.root / "calls.jsonl"
        self.home = self.root / "home"
        self.bin = self.root / "bin"
        self.home.mkdir()
        self.bin.mkdir()
        (self.root / "fake_editor.py").write_text(FAKE_EDITOR, encoding="utf-8")
        self.repo = self.root / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPTS / self.name, self.repo / "scripts" / self.name)
        self.project = self.add_project(self.repo / "unity" / "Chopstick")
        self.env = {
            **{key: value for key, value in os.environ.items() if key != "UNITY_EDITOR_PATH"},
            "HOME": str(self.home),
            "ProgramFiles": str(self.home),
            "PATH": os.pathsep.join([str(self.bin), *path_without_unity()]),
            "FAKE_UNITY_CALLS": str(self.calls_file),
        }

    @property
    def is_bash(self) -> bool:
        return self.name.endswith(".sh")

    def add_project(self, path: Path) -> Path:
        (path / "ProjectSettings").mkdir(parents=True)
        # Unity writes this file with Windows line endings on Windows.
        (path / "ProjectSettings" / "ProjectVersion.txt").write_bytes(
            f"m_EditorVersion: {VERSION}\r\n"
            f"m_EditorVersionWithRevision: {VERSION} (abc)\r\n".encode()
        )
        for platform in ("EditMode", "PlayMode"):
            tests = path / "Assets" / "Tests" / platform
            tests.mkdir(parents=True)
            (tests / "Example.cs").write_text("// A test\n", encoding="utf-8")
        return path

    def add_editor(self, path: Path) -> Path:
        """Put a fake editor at ``path``. Windows needs a file type it can run."""
        path.parent.mkdir(parents=True, exist_ok=True)
        command = f'"{sys.executable}" "{self.root / "fake_editor.py"}"'
        if WINDOWS and not self.is_bash:
            path = path.with_name(f"{path.name}.cmd")
            path.write_text(f'@{command} "%~f0" %*\n', encoding="utf-8")
        else:
            path.write_text(f'#!/bin/sh\nexec {command} "$0" "$@"\n', encoding="utf-8", newline="\n")
            path.chmod(0o755)
        return path

    def flag(self, option: str) -> str:
        return OPTIONS[option][0 if self.is_bash else 1]

    def run_raw(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        command = [self.shell]
        if not self.is_bash:
            command += ["-NoProfile", "-NonInteractive"]
            command += ["-ExecutionPolicy", "Bypass"] if WINDOWS else []
            command += ["-File"]
        return subprocess.run(
            [*command, str(self.repo / "scripts" / self.name), *args],
            cwd=self.root,
            env={**self.env, **env},
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )

    def run(self, *flags: str, env: dict[str, str] | None = None, **options: object):
        args = [self.flag(flag) for flag in flags]
        for option, value in options.items():
            args += [self.flag(option), str(value)]
        return self.run_raw(*args, **(env or {}))

    def calls(self) -> list[dict]:
        if not self.calls_file.exists():
            return []
        return [json.loads(line) for line in self.calls_file.read_text("utf-8").splitlines()]

    def editors(self) -> list[Path]:
        return [Path(call["editor"]) for call in self.calls()]


def path_without_unity() -> list[str]:
    """PATH without the folders of a Unity editor that is installed on this machine."""
    return [
        folder
        for folder in os.environ["PATH"].split(os.pathsep)
        if not any(shutil.which(name, path=folder) for name in ("unity-editor", "unity"))
    ]


def value_after(call: dict, flag: str) -> Path:
    return Path(call["args"][call["args"].index(flag) + 1])


@pytest.fixture(params=["check_unity.sh", "check_unity.ps1"])
def script(request, tmp_path) -> Script:
    shell = find_bash() if request.param.endswith(".sh") else find_powershell()
    if shell is None:
        message = f"no shell for {request.param}"
        # A skipped test in CI would hide that a script isn't covered any more.
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    return Script(request.param, shell, tmp_path)


@pytest.fixture
def no_shared_editor() -> None:
    installed = [str(path) for path in SHARED_EDITORS if path.exists()]
    if installed:
        pytest.skip(f"Unity is installed at {installed[0]}")


# Finding the editor


def test_explicit_path_wins_over_the_environment_and_path(script):
    explicit = script.add_editor(script.root / "explicit" / "Unity")
    other = script.add_editor(script.root / "other" / "Unity")
    script.add_editor(script.bin / "unity-editor")

    result = script.run("skip_tests", unity=explicit, env={"UNITY_EDITOR_PATH": str(other)})

    assert result.returncode == 0, result.stderr
    assert script.editors() == [explicit]


def test_environment_variable_wins_over_path(script):
    editor = script.add_editor(script.root / "from env" / "Unity")
    script.add_editor(script.bin / "unity-editor")

    result = script.run("skip_tests", env={"UNITY_EDITOR_PATH": str(editor)})

    assert result.returncode == 0, result.stderr
    assert script.editors() == [editor]


@pytest.mark.parametrize("given_as", ["option", "environment"])
def test_wrong_editor_path_fails_instead_of_using_another_editor(script, given_as):
    script.add_editor(script.bin / "unity-editor")
    missing = str(script.root / "missing" / "Unity")

    if given_as == "option":
        result = script.run("skip_tests", unity=missing)
    else:
        result = script.run("skip_tests", env={"UNITY_EDITOR_PATH": missing})

    assert result.returncode == 1
    assert "missing" in result.stderr
    assert script.calls() == []


def test_hub_install_of_the_pinned_version_wins_over_path(script, no_shared_editor):
    if script.is_bash or sys.platform == "linux":
        editor = script.home / "Unity" / "Hub" / "Editor" / VERSION / "Editor" / "Unity"
        script.add_editor(editor)
    elif WINDOWS:
        pytest.skip("the script looks for Unity.exe, and the fake editor can't be an .exe")
    else:
        pytest.skip("the script looks in /Applications, which a test can't redirect")
    script.add_editor(script.bin / "unity-editor")

    result = script.run("skip_tests")

    assert result.returncode == 0, result.stderr
    assert script.editors() == [editor]


@pytest.mark.parametrize(
    ("installed", "expected"),
    [(["unity-editor"], 0), (["unity"], 0), (["unity", "unity-editor"], 1)],
)
def test_path_fallback_prefers_unity_editor(script, no_shared_editor, installed, expected):
    editors = [script.add_editor(script.bin / name) for name in installed]

    result = script.run("skip_tests")

    assert result.returncode == 0, result.stderr
    (used,) = script.editors()
    assert used.samefile(editors[expected])


def test_missing_editor_names_the_version_and_the_ways_to_set_a_path(script, no_shared_editor):
    result = script.run("skip_tests")

    assert result.returncode == 1
    # PowerShell wraps long errors at the width of the console.
    message = "".join(result.stderr.split())
    for text in (VERSION, script.flag("unity"), "UNITY_EDITOR_PATH"):
        assert text in message


# Arguments


def test_default_project_and_log_folder(script):
    editor = script.add_editor(script.root / "editor" / "Unity")

    result = script.run("skip_tests", unity=editor)

    assert result.returncode == 0, result.stderr
    (call,) = script.calls()
    logs = script.project / "Logs"
    assert call["args"][:3] == ["-batchmode", "-nographics", "-quit"]
    assert value_after(call, "-projectPath").samefile(script.project)
    assert value_after(call, "-logFile").parent.samefile(logs)


def test_paths_with_spaces_stay_one_argument(script):
    editor = script.add_editor(script.root / "my editor" / "Unity")
    project = script.add_project(script.root / "my project" / "Chopstick two")
    logs = script.root / "my logs" / "run 1"

    result = script.run(unity=editor, project=project, logs=logs)

    assert result.returncode == 0, result.stderr
    assert script.editors() == [editor] * 3
    for call in script.calls():
        assert value_after(call, "-projectPath") == project
        assert value_after(call, "-logFile").parent == logs
    assert logs.is_dir()
    # A custom log folder replaces the default one.
    assert not (project / "Logs").exists()


@pytest.mark.parametrize(
    "written_as",
    [
        "{parent}/./{name}",
        "{parent}/{name}/../{name}",
        pytest.param(
            "{parent}\\{name}",
            marks=pytest.mark.skipif(not WINDOWS, reason="backslash isn't a separator here"),
        ),
    ],
)
def test_project_path_can_be_written_in_other_ways(script, written_as):
    editor = script.add_editor(script.root / "editor" / "Unity")
    project = script.add_project(script.root / "elsewhere" / "Game")
    path = written_as.format(parent=project.parent.as_posix(), name=project.name)

    result = script.run("skip_tests", unity=editor, project=path)

    assert result.returncode == 0, result.stderr
    (call,) = script.calls()
    assert value_after(call, "-projectPath").samefile(project)
    assert value_after(call, "-logFile").parent.samefile(project / "Logs")


def test_relative_paths_start_at_the_current_folder(script):
    script.add_editor(script.root / "editor" / "Unity")
    project = script.add_project(script.root / "elsewhere" / "Game")
    name = "Unity.cmd" if WINDOWS and not script.is_bash else "Unity"

    result = script.run(
        "skip_tests", unity=f"editor/{name}", project="elsewhere/Game", logs="my-logs"
    )

    assert result.returncode == 0, result.stderr
    (call,) = script.calls()
    assert (script.root / value_after(call, "-projectPath")).samefile(project)
    assert (script.root / value_after(call, "-logFile")).parent.samefile(script.root / "my-logs")


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, ["EditMode", "PlayMode"]),
        ({"platform": "All"}, ["EditMode", "PlayMode"]),
        ({"platform": "EditMode"}, ["EditMode"]),
        ({"platform": "PlayMode"}, ["PlayMode"]),
    ],
)
def test_platform_selects_the_test_runs(script, options, expected):
    editor = script.add_editor(script.root / "editor" / "Unity")

    result = script.run(unity=editor, **options)

    assert result.returncode == 0, result.stderr
    compile_call, *test_calls = script.calls()
    assert "-runTests" not in compile_call["args"]
    assert [str(value_after(call, "-testPlatform")) for call in test_calls] == expected
    assert all("-runTests" in call["args"] for call in test_calls)
    results = [value_after(call, "-testResults").name for call in test_calls]
    assert results == [f"{platform.lower()}-results.xml" for platform in expected]


@pytest.mark.parametrize("problem", ["unknown option", "missing value", "unknown platform"])
def test_wrong_arguments_stop_before_the_editor_starts(script, problem):
    editor = script.add_editor(script.root / "editor" / "Unity")
    args = [script.flag("unity"), str(editor)]
    args += {
        "unknown option": ["--nope" if script.is_bash else "-Nope"],
        "missing value": [script.flag("logs")],
        "unknown platform": [script.flag("platform"), "Editor"],
    }[problem]

    result = script.run_raw(*args)

    # PowerShell checks the arguments itself and always exits with 1.
    assert result.returncode == (2 if script.is_bash else 1)
    mentioned = {"unknown option": "nope", "missing value": "log", "unknown platform": "platform"}
    assert mentioned[problem] in result.stderr.lower().replace("-", "")
    assert script.calls() == []


@pytest.mark.parametrize("problem", ["no project", "no version file", "no version"])
def test_unusable_project_stops_before_the_editor_starts(script, problem):
    editor = script.add_editor(script.root / "editor" / "Unity")
    version_file = script.project / "ProjectSettings" / "ProjectVersion.txt"
    if problem == "no project":
        shutil.rmtree(script.project)
    elif problem == "no version file":
        version_file.unlink()
    else:
        version_file.write_text("something: else\n", encoding="utf-8")

    result = script.run("skip_tests", unity=editor)

    assert result.returncode == 1
    assert result.stderr.strip()
    assert script.calls() == []


def test_help_lists_every_option():
    bash = find_bash()
    if bash is None:
        pytest.skip("no Bash")
    result = subprocess.run(
        [bash, (SCRIPTS / "check_unity.sh").as_posix(), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0
    assert all(flags[0] in result.stdout for flags in OPTIONS.values())


# What the editor reports back


@pytest.mark.parametrize(
    "editor_result",
    [{"FAKE_UNITY_EXIT": "3"}, {"FAKE_UNITY_LOG": "Scripts have compiler errors.\n"}],
    ids=["exit code", "compiler errors in the log"],
)
def test_failed_compile_stops_the_run(script, editor_result):
    editor = script.add_editor(script.root / "editor" / "Unity")

    result = script.run(unity=editor, env=editor_result)

    assert result.returncode == 1
    assert len(script.calls()) == 1

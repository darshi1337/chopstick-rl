#!/usr/bin/env bash
set -euo pipefail

# Run Unity in batch mode to import the project, compile C# scripts, and run
# Unity Test Framework suites when present under unity/Chopstick/Assets/Tests.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UNITY_PATH="${UNITY_EDITOR_PATH:-}"
PROJECT_PATH="${REPO_ROOT}/unity/Chopstick"
LOG_DIR=""
SKIP_TESTS=false
TEST_PLATFORM="All"

usage() {
  cat <<'EOF'
Usage: scripts/check_unity.sh [options]

Options:
  --unity-path PATH     Explicit path to the Unity Editor binary (overrides UNITY_EDITOR_PATH)
  --project-path PATH   Path to the Unity project (default: unity/Chopstick)
  --log-dir PATH        Directory for Unity logs and test XML (default: <project>/Logs)
  --skip-tests          Only run project import and C# compilation check
  --test-platform MODE  One of: All, EditMode, PlayMode (default: All)
  -h, --help            Show this help message
EOF
}

require_value() {
  if [[ $# -lt 2 ]]; then
    echo "Missing value for $1" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --unity-path)
      require_value "$@"
      UNITY_PATH="$2"
      shift 2
      ;;
    --project-path)
      require_value "$@"
      PROJECT_PATH="$2"
      shift 2
      ;;
    --log-dir)
      require_value "$@"
      LOG_DIR="$2"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=true
      shift
      ;;
    --test-platform)
      require_value "$@"
      TEST_PLATFORM="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${TEST_PLATFORM}" in
  All|EditMode|PlayMode) ;;
  *)
    echo "Invalid --test-platform '${TEST_PLATFORM}'. Expected All, EditMode, or PlayMode." >&2
    exit 2
    ;;
esac

if [[ ! -d "${PROJECT_PATH}" ]]; then
  echo "Unity project directory not found: ${PROJECT_PATH}" >&2
  exit 1
fi

VERSION_FILE="${PROJECT_PATH}/ProjectSettings/ProjectVersion.txt"
if [[ ! -f "${VERSION_FILE}" ]]; then
  echo "ProjectVersion.txt not found at: ${VERSION_FILE}" >&2
  exit 1
fi

PINNED_VERSION="$(awk '/^[[:space:]]*m_EditorVersion:/ {print $2; exit}' "${VERSION_FILE}" | tr -d '\r')"
if [[ -z "${PINNED_VERSION}" ]]; then
  echo "Could not parse m_EditorVersion from ${VERSION_FILE}" >&2
  exit 1
fi

resolve_unity() {
  if [[ -n "${UNITY_PATH}" ]]; then
    if [[ -x "${UNITY_PATH}" ]]; then
      echo "${UNITY_PATH}"
      return 0
    fi
    echo "Specified Unity executable not found or not executable: ${UNITY_PATH}" >&2
    return 1
  fi

  local candidates=(
    "/opt/unity/Editor/Unity"
    "${HOME}/Unity/Hub/Editor/${PINNED_VERSION}/Editor/Unity"
    "/usr/bin/unity-editor"
    "/Applications/Unity/Hub/Editor/${PINNED_VERSION}/Unity.app/Contents/MacOS/Unity"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done

  local command_path
  command_path="$(command -v unity-editor || true)"
  if [[ -z "${command_path}" ]]; then
    command_path="$(command -v unity || true)"
  fi
  if [[ -n "${command_path}" && -x "${command_path}" ]]; then
    echo "${command_path}"
    return 0
  fi

  echo "Unity Editor ${PINNED_VERSION} not found. Install Unity ${PINNED_VERSION} via Unity Hub, or pass --unity-path / set UNITY_EDITOR_PATH." >&2
  return 1
}

show_log_failure() {
  local step_name="$1"
  local log_file="$2"
  echo "::error::${step_name} failed. See Unity log: ${log_file}" >&2
  if [[ -f "${log_file}" ]]; then
    echo "" >&2
    echo "--- Matched error lines from ${log_file} ---" >&2
    grep -E 'error CS[0-9]+|Scripts have compiler errors|Compilation failed|AssertionException|FAIL' "${log_file}" | head -n 50 >&2 || true
    echo "" >&2
    echo "--- Tail of ${log_file} ---" >&2
    tail -n 60 "${log_file}" >&2 || true
  fi
}

run_unity_step() {
  local step_name="$1"
  local log_file="$2"
  shift 2

  echo "[${step_name}] Running Unity ${PINNED_VERSION}..."
  local start_ts end_ts elapsed
  start_ts="$(date +%s)"
  if ! "${RESOLVED_UNITY}" "$@"; then
    show_log_failure "${step_name}" "${log_file}"
    return 1
  fi
  end_ts="$(date +%s)"
  elapsed="$((end_ts - start_ts))"

  if [[ -f "${log_file}" ]] && grep -q 'Scripts have compiler errors' "${log_file}"; then
    show_log_failure "${step_name}" "${log_file}"
    return 1
  fi

  echo "[${step_name}] Passed in ${elapsed}s. Log: ${log_file}"
}

RESOLVED_UNITY="$(resolve_unity)"

if [[ -z "${LOG_DIR}" ]]; then
  LOG_DIR="${PROJECT_PATH}/Logs"
fi
mkdir -p "${LOG_DIR}"

echo "Unity executable: ${RESOLVED_UNITY}"
echo "Unity project:    ${PROJECT_PATH}"
echo "Pinned version:   ${PINNED_VERSION}"
echo "Log directory:    ${LOG_DIR}"

COMPILE_LOG="${LOG_DIR}/check-unity-compile.log"
run_unity_step \
  "Unity import & C# compile" \
  "${COMPILE_LOG}" \
  -batchmode -nographics -quit \
  -projectPath "${PROJECT_PATH}" \
  -logFile "${COMPILE_LOG}"

if [[ "${SKIP_TESTS}" == "true" ]]; then
  echo "Skipping Unity Test Framework suites (--skip-tests)."
  exit 0
fi

TESTS_ROOT="${PROJECT_PATH}/Assets/Tests"
EDITMODE_DIR="${TESTS_ROOT}/EditMode"
PLAYMODE_DIR="${TESTS_ROOT}/PlayMode"

if [[ ! -d "${TESTS_ROOT}" ]] || ! find "${TESTS_ROOT}" -type f \( -name '*.asmdef' -o -name '*.cs' \) | grep -q .; then
  echo "No Unity test assemblies found under ${TESTS_ROOT}; skipping test execution."
  exit 0
fi

RUN_EDITMODE=false
RUN_PLAYMODE=false

if [[ "${TEST_PLATFORM}" == "All" || "${TEST_PLATFORM}" == "EditMode" ]] && [[ -d "${EDITMODE_DIR}" ]]; then
  RUN_EDITMODE=true
fi
if [[ "${TEST_PLATFORM}" == "All" || "${TEST_PLATFORM}" == "PlayMode" ]] && [[ -d "${PLAYMODE_DIR}" ]]; then
  RUN_PLAYMODE=true
fi

if [[ "${RUN_EDITMODE}" == "false" && "${RUN_PLAYMODE}" == "false" ]]; then
  case "${TEST_PLATFORM}" in
    All|EditMode) RUN_EDITMODE=true ;;
    PlayMode) RUN_PLAYMODE=true ;;
  esac
fi

if [[ "${RUN_EDITMODE}" == "true" ]]; then
  EDITMODE_LOG="${LOG_DIR}/check-unity-editmode.log"
  EDITMODE_RESULTS="${LOG_DIR}/editmode-results.xml"
  run_unity_step \
    "Unity EditMode tests" \
    "${EDITMODE_LOG}" \
    -batchmode -nographics \
    -projectPath "${PROJECT_PATH}" \
    -runTests -testPlatform EditMode \
    -testResults "${EDITMODE_RESULTS}" \
    -logFile "${EDITMODE_LOG}"
fi

if [[ "${RUN_PLAYMODE}" == "true" ]]; then
  PLAYMODE_LOG="${LOG_DIR}/check-unity-playmode.log"
  PLAYMODE_RESULTS="${LOG_DIR}/playmode-results.xml"
  run_unity_step \
    "Unity PlayMode tests" \
    "${PLAYMODE_LOG}" \
    -batchmode -nographics \
    -projectPath "${PROJECT_PATH}" \
    -runTests -testPlatform PlayMode \
    -testResults "${PLAYMODE_RESULTS}" \
    -logFile "${PLAYMODE_LOG}"
fi

echo "Unity batchmode check completed successfully."

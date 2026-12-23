#!/usr/bin/env bash
# Push exp_d/d13/ (LIBERO D13 + RoboLab D13: code, ckpts, policies, evals,
# diagnostics, reports, tables, figures) from 166 -> hl@10.132.26.165,
# directly overwriting corresponding files under /data2/huangxiangyun/project/icl/exp_d/d13/.
#
# Uses SSH ControlMaster multiplexing so you only enter the SSH password ONCE.
# Dereferences symlinks (-L) so absolute /data4/... symlinks become real files on 165.
#
# Usage:
#   1) Preview local sizes by category (no network):
#        bash sync_d13_to_165.sh --plan
#   2) Preview exact rsync transfer (no remote changes):
#        bash sync_d13_to_165.sh --dry-run
#   3) Standard push (code + reports + evals + diagnostics + all policies +
#      all encoder_ema.pt + chunk_caches + robolab demos; skips latest_full.pt & logs):
#        bash sync_d13_to_165.sh
#   4) Fast lightweight push (code + reports + evals + diagnostics + all best.pt +
#      final/16K encoder_ema.pt + real_prompts; skips demos, huge caches, mp4s, logs):
#        bash sync_d13_to_165.sh --lite
#   5) Full push (literally everything incl. latest_full.pt optimizer states & logs):
#        bash sync_d13_to_165.sh --all

set -euo pipefail

# ---------------- Defaults (override via env or CLI flags) ----------------
LOCAL_ROOT="${LOCAL_ROOT:-/data4/buaahuangxiangyun/project/icl}"
REMOTE_HOST="${REMOTE_HOST:-hl@10.132.26.165}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_ROOT="${REMOTE_ROOT:-/data2/huangxiangyun/project/icl}"
SSH_EXTRA_OPTS="${SSH_EXTRA_OPTS:-}"
RSYNC_BWLIMIT="${RSYNC_BWLIMIT:-0}"
MAX_RETRIES="${MAX_RETRIES:-5}"

MODE="standard"       # standard | lite | all
MODE_PLAN=0
MODE_DRY_RUN=0
FORCE_OVERWRITE=0
DO_DELETE=0
USE_MULTIPLEX=1

usage() {
  cat <<'EOF'
Usage: bash sync_d13_to_165.sh [OPTIONS]

Push exp_d/d13/ from 166 (/data4/buaahuangxiangyun/project/icl/exp_d/d13/)
to hl@10.132.26.165:/data2/huangxiangyun/project/icl/exp_d/d13/,
directly overwriting existing files on the remote machine.

Modes (mutually exclusive; default: standard):
  (default)          Standard sync: ALL code, reports, tables, figures, audit,
                     diagnostics, LIBERO+RoboLab evals & policy best.pt, ALL
                     encoder_ema.pt (final+milestones), chunk_cache_32x768.pt,
                     robolab chunk_caches/real_prompts/demos.
                     Skips only: latest_full.pt (optimizer states), logs/, junk.
  --lite             Fast core sync (~5 GB total): code, reports, tables, figures,
                     audit, diagnostics, ALL policy best.pt, ALL evals (excl. mp4),
                     real_prompts, final & step_016000 encoder_ema.pt.
                     Skips: latest_full.pt, chunk_cache_32x768.pt, robolab demos &
                     chunk_caches, intermediate milestones (39K/59K), mp4, logs/.
  --all              Full sync (~41 GB): everything under exp_d/d13/ including
                     latest_full.pt optimizer states, mp4s, and logs/.

Options:
  --plan             Local inventory & size breakdown only (no SSH/network).
  -n, --dry-run      Run rsync --dry-run --stats (no remote files modified).
  --force            Pass -I (--ignore-times) to force re-upload & overwrite even
                     files with matching size & mtime.
  --delete           Pass --delete to also remove extraneous remote files under
                     exp_d/d13/ (off by default).
  --bwlimit KBPS     Limit rsync bandwidth in KiB/s (default: 0 = unlimited).
  --max-retries N    Retry attempts on transient network errors (default: 5).
  --no-multiplex     Disable SSH ControlMaster multiplexing.
  -h, --help         Show this help message.

Environment overrides:
  REMOTE_HOST      (default: hl@10.132.26.165)
  REMOTE_PORT      (default: 22)
  REMOTE_ROOT      (default: /data2/huangxiangyun/project/icl)
  LOCAL_ROOT       (default: /data4/buaahuangxiangyun/project/icl)
  SSH_EXTRA_OPTS   (e.g. "-i ~/.ssh/id_ed25519")
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lite)          MODE="lite"; shift ;;
    --all|--full)    MODE="all"; shift ;;
    --plan)          MODE_PLAN=1; shift ;;
    -n|--dry-run)    MODE_DRY_RUN=1; shift ;;
    --force)         FORCE_OVERWRITE=1; shift ;;
    --delete)        DO_DELETE=1; shift ;;
    --bwlimit)       RSYNC_BWLIMIT="${2:?missing value for --bwlimit}"; shift 2 ;;
    --max-retries)   MAX_RETRIES="${2:?missing value for --max-retries}"; shift 2 ;;
    --no-multiplex)  USE_MULTIPLEX=0; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SRC_DIR="${LOCAL_ROOT}/exp_d/d13"
DST_DIR="${REMOTE_ROOT}/exp_d/d13"

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "ERROR: Source directory does not exist: ${SRC_DIR}" >&2
  exit 1
fi

# ---------------- Build rsync filter rules ----------------
RSYNC_EXCLUDES=(
  "--exclude=__pycache__/"
  "--exclude=*.pyc"
  "--exclude=*.pyo"
  "--exclude=*.tmp"
  "--exclude=*.lock"
  "--exclude=*.sock"
  "--exclude=.encode_dataset.lock"
  "--exclude=matplotlib/"
  "--exclude=.DS_Store"
)

if [[ "${MODE}" == "standard" ]]; then
  RSYNC_EXCLUDES+=(
    "--exclude=latest_full.pt"
    "--exclude=outputs/logs/"
    "--exclude=robolab/outputs/logs/"
  )
elif [[ "${MODE}" == "lite" ]]; then
  RSYNC_EXCLUDES+=(
    "--exclude=latest_full.pt"
    "--exclude=chunk_cache_32x768.pt"
    "--exclude=outputs/logs/"
    "--exclude=robolab/outputs/logs/"
    "--exclude=robolab/outputs/demos/"
    "--exclude=robolab/outputs/chunk_caches/"
    "--exclude=*.mp4"
    "--exclude=milestones/step_019818/"
    "--exclude=milestones/step_019819/"
    "--exclude=milestones/step_039636/"
    "--exclude=milestones/step_039638/"
    "--exclude=milestones/step_059455/"
    "--exclude=milestones/step_079273/"
  )
fi

echo "========================================================================"
echo " Push D13 (LIBERO + RoboLab) -> ${REMOTE_HOST}"
echo "------------------------------------------------------------------------"
echo " Source : ${SRC_DIR}/"
echo " Target : ${REMOTE_HOST}:${DST_DIR}/"
echo " Mode   : ${MODE}$(if (( MODE_DRY_RUN )); then echo " [DRY-RUN]"; fi)$(if (( FORCE_OVERWRITE )); then echo " [FORCE -I]"; fi)$(if (( DO_DELETE )); then echo " [--delete]"; fi)"
echo " Policy : Direct overwrite of target files (no -u / no --ignore-existing; -L dereferences symlinks)"
echo "========================================================================"

if (( MODE_PLAN )); then
  echo ""
  echo "[Local Size Breakdown under exp_d/d13/]"
  du -sh \
    "${SRC_DIR}"/*.py "${SRC_DIR}"/*.md "${SRC_DIR}/scripts" "${SRC_DIR}/tests" \
    "${SRC_DIR}/outputs/REPORT.md" \
    "${SRC_DIR}/outputs/d13_summary.json" \
    "${SRC_DIR}/outputs/tables" \
    "${SRC_DIR}/outputs/figures" \
    "${SRC_DIR}/outputs/audit" \
    "${SRC_DIR}/outputs/diagnostics" \
    "${SRC_DIR}/outputs/policies" \
    "${SRC_DIR}/outputs/eval" \
    "${SRC_DIR}/outputs/pretrain" \
    "${SRC_DIR}/robolab/outputs/robolab_summary.json" \
    "${SRC_DIR}/robolab/outputs/tables" \
    "${SRC_DIR}/robolab/outputs/figures" \
    "${SRC_DIR}/robolab/outputs/policies" \
    "${SRC_DIR}/robolab/outputs/eval" \
    "${SRC_DIR}/robolab/outputs/real_prompts" \
    "${SRC_DIR}/robolab/outputs/chunk_caches" \
    "${SRC_DIR}/robolab/outputs/demos" \
    2>/dev/null || true
  echo ""
  echo "[Exact File Count & Total Bytes Selected for Mode='${MODE}']"
  rsync -anL --stats "${RSYNC_EXCLUDES[@]}" "${SRC_DIR}/" /tmp/__d13_plan_empty_dir_$$/ 2>/dev/null | grep -E "Number of|Total file size" || true
  rm -rf "/tmp/__d13_plan_empty_dir_$$"
  echo ""
  echo "Tip: Run 'bash sync_d13_to_165.sh --dry-run' (or add --lite / --all) to preview exact remote delta."
  exit 0
fi

for cmd in ssh rsync; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Required command not found: ${cmd}" >&2
    exit 1
  fi
done

CTRL_SOCK="/tmp/ssh_d13_push_$(id -u)_$$.sock"
KNOWN_HOSTS_FILE="${HOME}/.ssh/known_hosts"
if ! (mkdir -p "${HOME}/.ssh" 2>/dev/null && chmod 700 "${HOME}/.ssh" 2>/dev/null && test -w "${HOME}/.ssh"); then
  mkdir -p "${LOCAL_ROOT}/logs"
  KNOWN_HOSTS_FILE="${LOCAL_ROOT}/logs/.ssh_known_hosts"
fi

SSH_BASE_OPTS=(
  -p "${REMOTE_PORT}"
  -o StrictHostKeyChecking=accept-new
  -o "UserKnownHostsFile=${KNOWN_HOSTS_FILE}"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
  -o ConnectTimeout=20
)
if [[ -n "${SSH_EXTRA_OPTS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${SSH_EXTRA_OPTS})
  SSH_BASE_OPTS+=("${EXTRA_ARR[@]}")
fi

cleanup() {
  if [[ "${USE_MULTIPLEX}" -eq 1 && -S "${CTRL_SOCK}" ]]; then
    ssh "${SSH_BASE_OPTS[@]}" -o ControlPath="${CTRL_SOCK}" -O exit "${REMOTE_HOST}" >/dev/null 2>&1 || true
  fi
  rm -f "${CTRL_SOCK}"
}
trap cleanup EXIT

open_ssh_master() {
  if [[ "${USE_MULTIPLEX}" -ne 1 ]]; then
    return 0
  fi
  if [[ -S "${CTRL_SOCK}" ]] && ssh "${SSH_BASE_OPTS[@]}" -o ControlPath="${CTRL_SOCK}" -O check "${REMOTE_HOST}" >/dev/null 2>&1; then
    return 0
  fi
  rm -f "${CTRL_SOCK}"
  echo "[SSH] Connecting to ${REMOTE_HOST}:${REMOTE_PORT} (ControlMaster; password needed once)..."
  ssh "${SSH_BASE_OPTS[@]}" -o ControlMaster=yes -o ControlPath="${CTRL_SOCK}" -Nf "${REMOTE_HOST}"
  echo "[SSH] Multiplexed session established."
}

run_ssh() {
  if [[ "${USE_MULTIPLEX}" -eq 1 ]]; then
    open_ssh_master
    ssh "${SSH_BASE_OPTS[@]}" -o ControlMaster=no -o ControlPath="${CTRL_SOCK}" -o BatchMode=yes "${REMOTE_HOST}" "$@"
  else
    ssh "${SSH_BASE_OPTS[@]}" "${REMOTE_HOST}" "$@"
  fi
}

build_rsync_rsh() {
  local parts=(ssh "${SSH_BASE_OPTS[@]}")
  if [[ "${USE_MULTIPLEX}" -eq 1 ]]; then
    parts+=(-o ControlMaster=no -o "ControlPath=${CTRL_SOCK}" -o BatchMode=yes)
  fi
  local out=""
  local p
  for p in "${parts[@]}"; do
    out+="$(printf '%q ' "${p}")"
  done
  printf '%s' "${out% }"
}

open_ssh_master

echo "[1/3] Checking remote target & disk space..."
run_ssh "mkdir -p '${DST_DIR}' && df -h '${REMOTE_ROOT}' | awk 'NR==2 {printf \"Remote disk: %s free / %s total (%s used)\\n\", \$4, \$2, \$5}'"

# Build rsync arguments:
#   -a : archive (recursive, preserve perms/times)
#   -L : copy referent of symlinks (avoids broken /data4/... symlinks on /data2/...)
#   -v -h --progress --stats --partial : readable progress & resumable transfer
#   NOTE: intentionally NO -u and NO --ignore-existing -> local files directly overwrite remote!
RSYNC_ARGS=(
  -avhL
  --progress
  --stats
  --partial
)
if (( MODE_DRY_RUN )); then
  RSYNC_ARGS+=(--dry-run)
fi
if (( FORCE_OVERWRITE )); then
  RSYNC_ARGS+=(--ignore-times)
fi
if (( DO_DELETE )); then
  RSYNC_ARGS+=(--delete)
fi
if [[ "${RSYNC_BWLIMIT}" != "0" ]]; then
  RSYNC_ARGS+=("--bwlimit=${RSYNC_BWLIMIT}")
fi
RSYNC_ARGS+=("${RSYNC_EXCLUDES[@]}")

RSH_CMD="$(build_rsync_rsh)"

echo "[2/3] Running rsync push (${SRC_DIR}/ -> ${REMOTE_HOST}:${DST_DIR}/)..."
ATTEMPT=1
while true; do
  set +e
  rsync "${RSYNC_ARGS[@]}" -e "${RSH_CMD}" "${SRC_DIR}/" "${REMOTE_HOST}:${DST_DIR}/"
  RC=$?
  set -e
  if [[ "${RC}" -eq 0 ]]; then
    break
  fi
  if [[ "${ATTEMPT}" -ge "${MAX_RETRIES}" ]]; then
    echo "ERROR: rsync failed after ${MAX_RETRIES} attempts (last rc=${RC})" >&2
    exit "${RC}"
  fi
  echo "[WARN] rsync interrupted (rc=${RC}); retrying (${ATTEMPT}/${MAX_RETRIES}) in 5s..." >&2
  ATTEMPT=$((ATTEMPT + 1))
  sleep 5
  open_ssh_master
  RSH_CMD="$(build_rsync_rsh)"
done

if (( MODE_DRY_RUN )); then
  echo "[3/3] DRY-RUN complete. No files were modified on ${REMOTE_HOST}."
else
  echo "[3/3] Verifying key files on remote ${REMOTE_HOST}:${DST_DIR}/..."
  run_ssh "ls -lh '${DST_DIR}/REPORT.md' '${DST_DIR}/STATUS.md' '${DST_DIR}/outputs/d13_summary.json' '${DST_DIR}/robolab/REPORT_ROBOLAB.md' '${DST_DIR}/robolab/outputs/robolab_summary.json' 2>/dev/null || true"
  echo "=== [SYNC COMPLETE] exp_d/d13/ successfully pushed & overwritten on ${REMOTE_HOST}:${DST_DIR}/ ==="
fi

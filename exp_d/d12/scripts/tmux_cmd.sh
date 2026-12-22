#!/usr/bin/env bash
set -euo pipefail
# Launch a long-running command inside an isolated tmux server that auto-exits & cleans up on finish.
SESSION="$1"
shift

SOCK_DIR="/tmp/d12_tmux_${SESSION}"
mkdir -p -m 700 "$SOCK_DIR"
export TMUX_TMPDIR="$SOCK_DIR"
EC_FILE="${SOCK_DIR}/${SESSION}.ec"
rm -f "$EC_FILE"

CMD_STR=$(printf '%q ' "$@")
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "${CMD_STR}; ec=\$?; echo \$ec > '${EC_FILE}'; TMUX_TMPDIR='${SOCK_DIR}' tmux wait-for -S 'done_${SESSION}'; exit \$ec"
tmux wait-for "done_${SESSION}"

EC=1
if [ -f "$EC_FILE" ]; then
    EC=$(cat "$EC_FILE")
    rm -f "$EC_FILE"
fi
tmux kill-server 2>/dev/null || true
rm -rf "$SOCK_DIR" 2>/dev/null || true
exit "$EC"

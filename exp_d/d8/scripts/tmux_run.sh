#!/usr/bin/env bash
set -euo pipefail
SESSION="$1"
SCRIPT="$2"
DELAY="${3:-0}"

if [ "$DELAY" -gt 0 ]; then
    sleep "$DELAY"
fi

mkdir -p -m 700 /tmp/d8_tmux
export TMUX_TMPDIR=/tmp/d8_tmux
EC_FILE="/tmp/d8_tmux/${SESSION}.ec"
rm -f "$EC_FILE"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "bash '$SCRIPT'; ec=\$?; echo \$ec > '$EC_FILE'; TMUX_TMPDIR=/tmp/d8_tmux tmux wait-for -S 'done_${SESSION}'; exit \$ec"
tmux wait-for "done_${SESSION}"

EC=1
if [ -f "$EC_FILE" ]; then
    EC=$(cat "$EC_FILE")
    rm -f "$EC_FILE"
fi
exit "$EC"

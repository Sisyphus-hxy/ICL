#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
LOGDIR="$REPO/exp_d/d4_1/outputs/logs"
mkdir -p "$LOGDIR"

PY_6000D="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"

cat > "$LOGDIR/phase_a_main.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[D4.1 Phase A] Step 1: Shared-RAM Parallel Pretrain d41_graph (GPU4) + d41_full (GPU5)"
echo "  Uses ONE 53.7GB shared CPU RAM pool (~9-10 GiB VRAM per GPU, ZERO GPU pool OOM risk)"
CUDA_VISIBLE_DEVICES="$GPU4,$GPU5" $PY_6000D -u exp_d/d4_1/pretrain.py --parallel-both --seed 42

echo "[D4.1 Phase A] Step 2: Parallel offline repr & graph diagnostics on GPU4 and GPU5"
(
  export CUDA_VISIBLE_DEVICES="$GPU4"
  $PY_6000D -u exp_d/d4_1/eval_repr.py --arms d41_graph --seed 42
  $PY_6000D -u exp_d/d4_1/eval_graph_diag.py --arms d2_e38b d41_graph --seed 42
) > "$LOGDIR/phase_a_eval_gpu4.log" 2>&1 &
PID4=\$!

(
  export CUDA_VISIBLE_DEVICES="$GPU5"
  $PY_6000D -u exp_d/d4_1/eval_repr.py --arms d41_full --seed 42
  $PY_6000D -u exp_d/d4_1/eval_graph_diag.py --arms d41_full --seed 42
) > "$LOGDIR/phase_a_eval_gpu5.log" 2>&1 &
PID5=\$!

wait \$PID4
wait \$PID5
echo "[D4.1 Phase A] ALL DONE!"
touch "$LOGDIR/phase_a.done"
EOF

chmod +x "$LOGDIR/phase_a_main.sh"
rm -f "$LOGDIR/phase_a.done"

tmux kill-session -t d41_pretrain 2>/dev/null || true
tmux new-session -d -s d41_pretrain -n main "bash $LOGDIR/phase_a_main.sh 2>&1 | tee $LOGDIR/phase_a_main.log"
tmux ls
tmux list-windows -t d41_pretrain

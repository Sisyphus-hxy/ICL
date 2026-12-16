#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
LOGDIR="$REPO/exp_d/d4_1/outputs/logs"
mkdir -p "$LOGDIR"

PY_6000D="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"

cat > "$LOGDIR/phase_b_gpu4.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU4"
echo "[GPU4] Step 1: Train d41_graph Combination 5% S5 Policy (37.54M, 20K steps)"
$PY_6000D -u exp_d/d4_1/train_policy.py --variant d41_graph --benchmark combination --seed 42 --skip-parity
echo "[GPU4] Step 2: Eval d41_graph Combination MuJoCo CL (EGL=4, N=1000 + CF + no_demo)"
$PY_6000D -u exp_d/d4_1/eval_cl.py --role eval --variant d41_graph --benchmark combination --seed 42 --egl-id 4 --workers 16 --shard-size 25
echo "[GPU4] Step 3: Train d41_graph Goal Chain 5% S5 Policy (37.54M, 32,178 steps)"
$PY_6000D -u exp_d/d4_1/train_policy.py --variant d41_graph --benchmark chain --seed 42 --skip-parity
echo "[GPU4] Step 4: Eval d41_graph Goal Chain MuJoCo CL (EGL=4, N=1000 + CF + no_demo)"
$PY_6000D -u exp_d/d4_1/eval_cl.py --role eval --variant d41_graph --benchmark chain --seed 42 --egl-id 4 --workers 16 --shard-size 25
echo "[GPU4] PHASE B DONE!"
touch "$LOGDIR/phase_b_gpu4.done"
EOF

cat > "$LOGDIR/phase_b_gpu5.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU5"
echo "[GPU5] Step 1: Train d41_full Combination 5% S5 Policy (37.54M, 20K steps)"
$PY_6000D -u exp_d/d4_1/train_policy.py --variant d41_full --benchmark combination --seed 42 --skip-parity
echo "[GPU5] Step 2: Eval d41_full Combination MuJoCo CL (EGL=5, N=1000 + CF + no_demo)"
$PY_6000D -u exp_d/d4_1/eval_cl.py --role eval --variant d41_full --benchmark combination --seed 42 --egl-id 5 --workers 16 --shard-size 25
echo "[GPU5] Step 3: Train d41_full Goal Chain 5% S5 Policy (37.54M, 32,178 steps)"
$PY_6000D -u exp_d/d4_1/train_policy.py --variant d41_full --benchmark chain --seed 42 --skip-parity
echo "[GPU5] Step 4: Eval d41_full Goal Chain MuJoCo CL (EGL=5, N=1000 + CF + no_demo)"
$PY_6000D -u exp_d/d4_1/eval_cl.py --role eval --variant d41_full --benchmark chain --seed 42 --egl-id 5 --workers 16 --shard-size 25
echo "[GPU5] PHASE B DONE!"
touch "$LOGDIR/phase_b_gpu5.done"
EOF

chmod +x "$LOGDIR/phase_b_gpu4.sh" "$LOGDIR/phase_b_gpu5.sh"
rm -f "$LOGDIR/phase_b_gpu4.done" "$LOGDIR/phase_b_gpu5.done"

tmux kill-session -t d41_downstream 2>/dev/null || true
tmux new-session -d -s d41_downstream -n gpu4 "bash $LOGDIR/phase_b_gpu4.sh 2>&1 | tee $LOGDIR/phase_b_gpu4.log"
tmux new-window -t d41_downstream -n gpu5 "bash $LOGDIR/phase_b_gpu5.sh 2>&1 | tee $LOGDIR/phase_b_gpu5.log"
tmux ls
tmux list-windows -t d41_downstream

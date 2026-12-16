#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
LOGDIR="$REPO/exp_d/d4/outputs/logs"
mkdir -p "$LOGDIR"

PY_6000D="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"

cat > "$LOGDIR/phase_a_gpu4.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU4"
echo "[GPU4] Step 1: Pretrain d4_bilinear (12K steps, --gpu-resident)"
$PY_6000D -u exp_d/d4/pretrain.py --stage variant --variant d4_bilinear --seed 42 --gpu-resident
echo "[GPU4] Step 2: Eval d4_bilinear representation & probes"
$PY_6000D -u exp_d/d4/eval_repr.py --arms d4_bilinear --seed 42
echo "[GPU4] Step 3: Eval d4_bilinear pairwise dynamics graph diagnostics"
$PY_6000D -u exp_d/d4/eval_graph_diag.py --arms d4_bilinear --seed 42
echo "[GPU4] PHASE A DONE!"
touch "$LOGDIR/phase_a_gpu4.done"
EOF

cat > "$LOGDIR/phase_a_gpu5.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU5"
echo "[GPU5] Staggering 30s so GPU4 finishes initial pool read cleanly..."
sleep 30
echo "[GPU5] Step 1: Pretrain d4_dyngraph (12K steps, --gpu-resident)"
$PY_6000D -u exp_d/d4/pretrain.py --stage variant --variant d4_dyngraph --seed 42 --gpu-resident
echo "[GPU5] Step 2: Eval d4_dyngraph representation & probes"
$PY_6000D -u exp_d/d4/eval_repr.py --arms d4_dyngraph --seed 42
echo "[GPU5] Step 3: Eval d4_dyngraph pairwise dynamics graph diagnostics"
$PY_6000D -u exp_d/d4/eval_graph_diag.py --arms d4_dyngraph --seed 42
echo "[GPU5] PHASE A DONE!"
touch "$LOGDIR/phase_a_gpu5.done"
EOF

chmod +x "$LOGDIR/phase_a_gpu4.sh" "$LOGDIR/phase_a_gpu5.sh"
rm -f "$LOGDIR/phase_a_gpu4.done" "$LOGDIR/phase_a_gpu5.done"

tmux kill-session -t d4_pretrain 2>/dev/null || true
tmux new-session -d -s d4_pretrain -n gpu4 "bash $LOGDIR/phase_a_gpu4.sh 2>&1 | tee $LOGDIR/phase_a_gpu4.log"
tmux new-window -t d4_pretrain -n gpu5 "bash $LOGDIR/phase_a_gpu5.sh 2>&1 | tee $LOGDIR/phase_a_gpu5.log"
tmux ls
tmux list-windows -t d4_pretrain

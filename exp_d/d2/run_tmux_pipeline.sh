#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
LOGDIR="$REPO/exp_d/d2/outputs/logs"
mkdir -p "$LOGDIR"

PY_A6000="$REPO/bpp/env/bpp/bin/python"
PY_6000D="$REPO/bpp/env/bpp-sm120/bin/python"

GPU0="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
GPU2="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
GPU3="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"

cat > "$LOGDIR/job_gpu0.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU0"
echo "[GPU0] Step 1: Finish dino32_base Combination CL (CF + no_demo)"
$PY_A6000 -u exp_d/d2/eval_cl.py --role eval --variant dino32_base --benchmark combination --seed 42 --egl-id 0 --workers 20 --shard-size 25
echo "[GPU0] Step 2: Waiting for dino32_e38b chunk_cache_32x768.pt..."
while [ ! -f "$REPO/exp_d/d2/outputs/pretrain/dino32_e38b/seed42/chunk_cache_32x768.pt" ]; do sleep 15; done
echo "[GPU0] Step 3: Train dino32_e38b Goal Chain 5% S5 policy"
$PY_A6000 -u exp_d/d2/train_policy.py --variant dino32_e38b --benchmark chain --seed 42 --skip-parity
echo "[GPU0] Step 4: Eval dino32_e38b Goal Chain MuJoCo CL (EGL=0)"
$PY_A6000 -u exp_d/d2/eval_cl.py --role eval --variant dino32_e38b --benchmark chain --seed 42 --egl-id 0 --workers 20 --shard-size 25
echo "[GPU0] ALL DONE!"
EOF

cat > "$LOGDIR/job_gpu1.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU1"
echo "[GPU1] Step 1: Train dino32_base Goal Chain 5% S5 policy (full 32,178 steps)"
$PY_A6000 -u exp_d/d2/train_policy.py --variant dino32_base --benchmark chain --seed 42 --skip-parity
echo "[GPU1] Step 2: Eval dino32_base Goal Chain MuJoCo CL (EGL=1)"
$PY_A6000 -u exp_d/d2/eval_cl.py --role eval --variant dino32_base --benchmark chain --seed 42 --egl-id 1 --workers 20 --shard-size 25
echo "[GPU1] ALL DONE!"
EOF

cat > "$LOGDIR/job_gpu2.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU2"
echo "[GPU2] Step 1: Pretrain dino32_e38b (4K->16K, --gpu-resident)"
$PY_6000D -u exp_d/d2/pretrain.py --stage variant --variant dino32_e38b --seed 42 --nproc 1 --gpu-resident
echo "[GPU2] Step 2: Eval dino32_e38b retrieval & probes"
$PY_6000D -u exp_d/d2/eval_repr.py --arms dino32_e38b
echo "[GPU2] Step 3: Train dino32_e38b Combination 5% S5 policy"
$PY_6000D -u exp_d/d2/train_policy.py --variant dino32_e38b --benchmark combination --seed 42 --skip-parity
echo "[GPU2] Step 4: Eval dino32_e38b Combination MuJoCo CL (EGL=2)"
$PY_6000D -u exp_d/d2/eval_cl.py --role eval --variant dino32_e38b --benchmark combination --seed 42 --egl-id 2 --workers 20 --shard-size 25
echo "[GPU2] Step 5: Waiting for dino32_e38b_e41 chunk_cache_32x768.pt..."
while [ ! -f "$REPO/exp_d/d2/outputs/pretrain/dino32_e38b_e41/seed42/chunk_cache_32x768.pt" ]; do sleep 15; done
echo "[GPU2] Step 6: Train dino32_e38b_e41 Goal Chain 5% S5 policy"
$PY_6000D -u exp_d/d2/train_policy.py --variant dino32_e38b_e41 --benchmark chain --seed 42 --skip-parity
echo "[GPU2] Step 7: Eval dino32_e38b_e41 Goal Chain MuJoCo CL (EGL=2)"
$PY_6000D -u exp_d/d2/eval_cl.py --role eval --variant dino32_e38b_e41 --benchmark chain --seed 42 --egl-id 2 --workers 20 --shard-size 25
echo "[GPU2] ALL DONE!"
EOF

cat > "$LOGDIR/job_gpu3.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$REPO"
export CUDA_VISIBLE_DEVICES="$GPU3"
echo "[GPU3] Step 1: Pretrain dino32_e38b_e41 (4K->16K, --gpu-resident)"
$PY_6000D -u exp_d/d2/pretrain.py --stage variant --variant dino32_e38b_e41 --seed 42 --nproc 1 --gpu-resident
echo "[GPU3] Step 2: Eval dino32_e38b_e41 retrieval & probes"
$PY_6000D -u exp_d/d2/eval_repr.py --arms dino32_e38b_e41
echo "[GPU3] Step 3: Train dino32_e38b_e41 Combination 5% S5 policy"
$PY_6000D -u exp_d/d2/train_policy.py --variant dino32_e38b_e41 --benchmark combination --seed 42 --skip-parity
echo "[GPU3] Step 4: Eval dino32_e38b_e41 Combination MuJoCo CL (EGL=3)"
$PY_6000D -u exp_d/d2/eval_cl.py --role eval --variant dino32_e38b_e41 --benchmark combination --seed 42 --egl-id 3 --workers 20 --shard-size 25
echo "[GPU3] ALL DONE!"
EOF

chmod +x "$LOGDIR"/job_gpu*.sh

tmux kill-session -t d2 2>/dev/null || true
tmux new-session -d -s d2 -n gpu0 "bash $LOGDIR/job_gpu0.sh 2>&1 | tee $LOGDIR/gpu0.log"
tmux new-window -t d2 -n gpu1 "bash $LOGDIR/job_gpu1.sh 2>&1 | tee $LOGDIR/gpu1.log"
tmux new-window -t d2 -n gpu2 "bash $LOGDIR/job_gpu2.sh 2>&1 | tee $LOGDIR/gpu2.log"
tmux new-window -t d2 -n gpu3 "bash $LOGDIR/job_gpu3.sh 2>&1 | tee $LOGDIR/gpu3.log"
tmux ls
tmux list-windows -t d2

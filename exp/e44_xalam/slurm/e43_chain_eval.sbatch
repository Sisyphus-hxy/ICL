#!/usr/bin/env bash
#SBATCH --job-name=e43_ci_ch_ev
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/e43_chain_eval_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/e43_chain_eval_%j.log

set -euo pipefail
ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PROTOS=("$@")
if [ ${#PROTOS[@]} -eq 0 ]; then
  PROTOS=(default shifted)
fi

mkdir -p "$ROOT/exp/e44_xalam/outputs/logs" "$ROOT/exp/e43/outputs/closed_loop_pure5/chain_ctrl_singlevid_ci"
cd "$ROOT/exp"

EGL_ID=$("$ROOT/env/libero/.conda/bin/python" -c '
import ctypes
try:
    from mujoco.egl import egl_ext as egl
    q = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t))(egl.eglGetProcAddress("eglQueryDeviceAttribEXT"))
    for idx, h in enumerate(egl.eglQueryDevicesEXT()):
        ord_v = ctypes.c_ssize_t()
        if q(h, 0x323A, ctypes.byref(ord_v)) and ord_v.value == 0:
            print(idx)
            raise SystemExit(0)
except Exception:
    pass
print("0")
')
echo "=== E43-Ctrl-SingleVidCI Goal Chain CL Eval | protos=${PROTOS[*]} | job=${SLURM_JOB_ID:-local} | gpu=${CUDA_VISIBLE_DEVICES:-unset} | egl=${EGL_ID} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e43.train_eval_wholevid_policy \
  --role eval \
  --benchmark chain \
  --run-tag ctrl_singlevid_ci \
  --seed 42 \
  --checkpoint "$ROOT/exp/e43/outputs/policies_pure5/chain_ctrl_singlevid_ci/best.pt" \
  --eval-root "$ROOT/exp/e43/outputs/closed_loop_pure5/chain_ctrl_singlevid_ci" \
  --protocols "${PROTOS[@]}" \
  --egl-id "$EGL_ID" \
  --workers 10 \
  --shard-size 25 \
  --max-batch 24

echo "=== DONE E43-Ctrl-SingleVidCI Goal Chain CL Eval (${PROTOS[*]}) ==="

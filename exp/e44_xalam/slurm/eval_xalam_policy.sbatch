#!/usr/bin/env bash
#SBATCH --job-name=e44_pol_ev
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pol_eval_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pol_eval_%x_%j.log

set -euo pipefail
BENCH="${1:?Usage: sbatch eval_xalam_policy.sbatch <combination|chain> <run_tag> <proto1> [proto2 ...]}"
RUN_TAG="${2:?Usage: sbatch eval_xalam_policy.sbatch <combination|chain> <run_tag> <proto1> [proto2 ...]}"
shift 2
PROTOS=("$@")
if [ ${#PROTOS[@]} -eq 0 ]; then
  PROTOS=(default shifted)
fi

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e44_xalam/outputs/logs" "$ROOT/exp/e44_xalam/outputs/closed_loop_pure5/${BENCH}_${RUN_TAG}"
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

echo "=== E44 XALAM CL Eval | bench=$BENCH | tag=$RUN_TAG | protos=${PROTOS[*]} | job=${SLURM_JOB_ID:-local} | egl=${EGL_ID} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e44_xalam.train_eval_xalam_policy \
  --role eval \
  --benchmark "$BENCH" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --checkpoint "$ROOT/exp/e44_xalam/outputs/policies_pure5/${BENCH}_${RUN_TAG}/best.pt" \
  --eval-root "$ROOT/exp/e44_xalam/outputs/closed_loop_pure5/${BENCH}_${RUN_TAG}" \
  --protocols "${PROTOS[@]}" \
  --egl-id "$EGL_ID" \
  --workers 10 \
  --shard-size 25 \
  --max-batch 24

echo "=== DONE E44 XALAM CL Eval (${BENCH}_${RUN_TAG}: ${PROTOS[*]}) ==="

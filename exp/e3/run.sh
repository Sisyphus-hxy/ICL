#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source bpp/scripts/common.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYOPENGL_PLATFORM=egl MUJOCO_GL=egl PYNPUT_BACKEND=dummy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_ROOT=/usr/local/cuda-12.8 OPENPI_DATA_HOME=/data2/huangxiangyun/.cache/openpi
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=float32
export JAX_COMPILATION_CACHE_DIR="$BPP_ROOT/.cache/e3_jax"
stage=${1:-}
case "$stage" in
    teachers|align|transfer|rollout|parity) shift ;;
    report) shift; exec ContextFlow/.venv/bin/python -m e3.report "$@" ;;
    *) echo "Usage: bash e3/run.sh {teachers|align|transfer|rollout|parity|report}" >&2; exit 2 ;;
esac
read -ra devices <<< "${E3_GPUS:-GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 GPU-129d1a29-e94e-1067-e547-41ef6ea6df69}"
[[ ${#devices[@]} == 2 && ${devices[0]} != "${devices[1]}" ]]
if [[ $stage == rollout && $# -ge 4 && $1 == --family && $2 == cf_release && $3 == --release-half ]]; then
    case "$4" in
        1) devices=("${devices[0]}") ;;
        2) devices=("${devices[1]}") ;;
        *) echo "--release-half accepts 1 or 2" >&2; exit 2 ;;
    esac
fi
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv
for uuid in "${devices[@]}"; do
    [[ $(nvidia-smi -i "$uuid" --query-gpu=name --format=csv,noheader) == "NVIDIA RTX 6000D" ]]
    if [[ -n $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) && $uuid != "${E3_SHARED_GPU_UUID:-}" ]]; then
        echo "GPU $uuid has an active compute process; choose two idle RTX 6000D devices." >&2; exit 2
    fi
    CUDA_VISIBLE_DEVICES="$uuid" bpp/env/bpp-sm120/bin/python bpp/scripts/check_cuda.py
done
export CUDA_VISIBLE_DEVICES="${devices[0]}" E3_CF_GPU="${devices[-1]}"
if [[ $stage == align ]]; then export CUDA_VISIBLE_DEVICES="${devices[0]},${devices[1]}"; fi
exec bpp/env/bpp-sm120/bin/python -u -m "e3.$stage" "$@"

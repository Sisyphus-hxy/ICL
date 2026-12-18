#!/usr/bin/env bash
#SBATCH --job-name=e4-chain-abc
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=e4_chain/outputs/spatial_8x8/training/slurm-%j.log
#SBATCH --open-mode=append

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mode=${1:-all}
case "$mode" in all|cache|train|joint) ;; *) echo "Use all, cache, train or joint" >&2; exit 2 ;; esac
source env/train/common.sh
export E4_OUTPUT_ROOT="$PWD/e4_chain/outputs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU allocation}"
if [[ -z "${NCCL_RAS_ADDR:-}" ]]; then
    ras_port=$("$E4_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export NCCL_RAS_ADDR="127.0.0.1:$ras_port"
fi
run="$E4_OUTPUT_ROOT/spatial_8x8/training"
echo "job=$SLURM_JOB_ID host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
"$E4_PYTHON" - <<'PY'
import torch

if torch.cuda.device_count() != 4:
    raise RuntimeError(f"Expected 4 allocated GPUs, got {torch.cuda.device_count()}")
for i in range(4):
    with torch.cuda.device(i):
        p = torch.cuda.get_device_properties(i)
        if (p.major, p.minor) != (12, 0) or "RTX PRO 6000 Blackwell" not in p.name:
            raise RuntimeError(f"Unexpected device: {p.name} SM{p.major}{p.minor}")
        x = torch.ones(16, 16, device=f"cuda:{i}", dtype=torch.bfloat16)
        assert (x @ x).mean().item() == 16
        print(f"rank {i}: {p.name} {p.uuid}")
PY

extract_features() {
    echo "$(date -Is) Extracting and verifying 32x8x8x768 V-JEPA 2.1 features"
    "$E4_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m -- e4_chain.cache --from-rgb --workers-per-gpu 8
    "$E4_PYTHON" -m e4_chain.audit --cache
}

if [[ "$mode" == cache ]]; then
    extract_features
    exit 0
fi

if [[ "$mode" == joint ]]; then
    resume=()
    if [[ -f "$run/joint_fixed_frame/last.pt" ]]; then
        resume=(--resume)
    fi
    exec "$E4_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m -- e4_chain.joint --run "$run" --output "$run/joint_fixed_frame" "${resume[@]}"
fi

for stage in A B C; do
    if [[ "$stage" == B && "$mode" == all ]]; then
        extract_features
    fi
    resume=()
    if [[ -f "$run/$stage/last.pt" ]]; then
        resume=(--resume)
    fi
    echo "$(date -Is) Starting stage $stage"
    "$E4_PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 \
        -m -- e4_chain.train --stage "$stage" --batch-size 64 --run "$run" "${resume[@]}"
    echo "$(date -Is) Finished stage $stage"
done
"$E4_PYTHON" -m e4_chain.check --run "$run"

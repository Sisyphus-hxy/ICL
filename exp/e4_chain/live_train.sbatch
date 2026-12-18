#!/usr/bin/env bash
#SBATCH --job-name=e4-live-query
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=36
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=e4_chain/outputs/spatial_8x8/training/live_query_scratch/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
source env/train/common.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -z "${NCCL_RAS_ADDR:-}" ]]; then
    ras_port=$("$E4_PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export NCCL_RAS_ADDR="127.0.0.1:$ras_port"
fi
ranks=$("$E4_PYTHON" -c 'import torch; print(torch.cuda.device_count())')
exec "$E4_PYTHON" -m torch.distributed.run --standalone --nproc-per-node="$ranks" -m -- e4_chain.live_train "$@"

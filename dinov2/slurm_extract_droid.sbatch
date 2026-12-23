#!/usr/bin/env bash
#SBATCH --job-name=dinov2_droid_4x4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/caches/dinov2_reg_b14_s3_p4x4_droid/logs/slurm_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/caches/dinov2_reg_b14_s3_p4x4_droid/logs/slurm_%x_%j.log

set -euo pipefail

ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHON="/home/buaahuangxiangyun/miniconda3/envs/route2step_py310/bin/python"
export DATASET_DIR="${DATASET_DIR:-${ROOT}/datasets/droid_1.0.1}"
export STRIDE="${STRIDE:-3}"
export CAMERAS="${CAMERAS:-exterior_1_left,exterior_2_left,wrist_left}"
export NUM_SHARDS="${NUM_SHARDS:-16}"
export WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
export BATCH_SIZE="${BATCH_SIZE:-512}"
export DECODE_THREADS="${DECODE_THREADS:-2}"
export GPU_UUIDS="${CUDA_VISIBLE_DEVICES:-0}"

CACHE_DIR="${1:-${ROOT}/caches/dinov2_reg_b14_s${STRIDE}_p4x4_droid}"
mkdir -p "${CACHE_DIR}/logs"

bash "${ROOT}/dinov2/run_extract_droid.sh" "${CACHE_DIR}"

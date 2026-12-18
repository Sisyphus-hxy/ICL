#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cpu=ContextFlow/.venv/bin/python
gpu=bpp/env/bpp-sm120/bin/python
stage=${1:-all}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
select_gpus() {
    nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv
    if [[ -n "${E2_GPU_UUIDS:-}" ]]; then
        read -ra devices <<< "$E2_GPU_UUIDS"
    else
        mapfile -t devices < <(
            nvidia-smi --query-gpu=memory.used,uuid,name --format=csv,noheader,nounits |
                awk -F ', ' '$3 == "NVIDIA RTX 6000D" { print $1, $2 }' |
                sort -n | head -4 | awk '{print $2}'
        )
    fi
    if (( ${#devices[@]} == 0 )); then
        echo "Set E2_GPU_UUIDS to the space-separated CUDA device UUIDs." >&2
        exit 2
    fi
    export CUDA_VISIBLE_DEVICES=${devices[0]}
    "$gpu" -c 'import torch; x=torch.ones(8,8,device="cuda"); assert (x@x).mean().item()==8'
}
case "$stage" in
    cache|phase1|phase2|evaluation|all) select_gpus ;;
    score) ;;
    *) echo "Usage: bash e2/run.sh {cache|phase1|phase2|evaluation|score|all}" >&2; exit 2 ;;
esac
if [[ "$stage" == cache || "$stage" == all ]]; then
    "$gpu" -u -m e2.cache --gpus "${devices[@]}"
fi
if [[ "$stage" == phase1 || "$stage" == all ]]; then
    "$cpu" -m e2.split
    "$gpu" -u -m e2.sensitivity
    "$gpu" -u -m e2.phase1
fi
if [[ "$stage" == phase2 || "$stage" == all ]]; then
    "$gpu" -u -m e2.phase2
fi
if [[ "$stage" == evaluation || "$stage" == all ]]; then
    "$gpu" -u -m e2.predict
    "$cpu" -u -m e2.rollout --workers "${E2_WORKERS:-16}"
fi
if [[ "$stage" == evaluation || "$stage" == all || "$stage" == score ]]; then
    "$cpu" -u -m e2.score
fi

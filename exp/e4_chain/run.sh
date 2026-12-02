#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?use prepare, cache, A, B, C or joint}
shift
python_override=${E4_PYTHON:-}
if [[ -f env/train/common.sh && -x env/train/e4_chain/bin/python ]]; then
    source env/train/common.sh
fi
gpu=${python_override:-${E4_PYTHON:-bpp/env/bpp-sm120/bin/python}}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
if [[ $stage == prepare ]]; then
    exec "$gpu" -u -m e4_chain.prepare "$@"
fi
case "$stage" in cache|A|B|C|joint) ;; *) exit 2 ;; esac

# Resolve any inherited CUDA allocation before choosing devices by UUID.
selected=$("$gpu" - <<'PY'
import csv, os, subprocess, sys, torch
mask = os.environ.get("CUDA_VISIBLE_DEVICES")
allowed = None if mask is None else {
    "GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
    for i in range(torch.cuda.device_count())
}
out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"], text=True)
cards = {}
for uuid, name, used, total in csv.reader(out.splitlines(), skipinitialspace=True):
    if ("RTX PRO 6000 Blackwell" in name or name == "NVIDIA RTX 6000D") and (allowed is None or uuid in allowed):
        cards[uuid] = (name, int(used), int(total))
ids = os.environ.get("E4_GPU_UUIDS", "").replace(",", " ").split()
if not ids:
    ids = [u for u, (_, used, _) in cards.items() if used < 1024][:4]
if not (2 <= len(ids) <= 4 and len(set(ids)) == len(ids) and all(u in cards for u in ids)):
    sys.exit("Select 2–4 distinct allocated RTX PRO 6000 Blackwell / RTX 6000D UUIDs with E4_GPU_UUIDS")
for u in ids:
    name, used, total = cards[u]
    print(f"{u} {name} {total-used}/{total} MiB free", file=sys.stderr)
print(",".join(ids))
PY
)
export CUDA_VISIBLE_DEVICES="$selected"
IFS=, read -ra devices <<< "$selected"
"$gpu" -c 'import torch
for i in range(torch.cuda.device_count()):
    x=torch.ones(16,16,device=f"cuda:{i}",dtype=torch.bfloat16)
    assert (x@x).mean().item()==16'
if [[ $stage == cache ]]; then
    exec "$gpu" -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" -m -- e4_chain.cache "$@"
fi
if [[ $stage == joint ]]; then
    if (( ${#devices[@]} != 4 )); then
        echo "Joint training requires four allocated GPUs" >&2
        exit 2
    fi
    exec "$gpu" -m torch.distributed.run --standalone --nproc-per-node=4 -m -- e4_chain.joint "$@"
fi
exec "$gpu" -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" -m -- e4_chain.train --stage "$stage" "$@"

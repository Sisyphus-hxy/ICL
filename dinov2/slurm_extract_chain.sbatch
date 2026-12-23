#!/usr/bin/env bash
#SBATCH --job-name=dinov2_chain
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/caches/dinov2_reg_b14_s4_liberogen/logs/slurm_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/caches/dinov2_reg_b14_s4_liberogen/logs/slurm_%x_%j.log

set -euo pipefail

ROOT="/data4/buaahuangxiangyun/project/icl"
PYTHON="/home/buaahuangxiangyun/miniconda3/envs/route2step_py310/bin/python"
CACHE_DIR="${1:-${ROOT}/caches/dinov2_reg_b14_s4_liberogen}"
WORKERS="${WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-512}"
LOG_DIR="${CACHE_DIR}/logs"

unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${LOG_DIR}" "${CACHE_DIR}/shards"
cd "${ROOT}"

echo "=== DINOv2-reg LIBERO-Gen Chain Extraction ==="
echo "Date       : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Job ID     : ${SLURM_JOB_ID:-local}"
echo "Host       : $(hostname)"
echo "GPU        : CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "CPUs / Mem : ${SLURM_CPUS_PER_TASK:-unset} CPUs / ${SLURM_MEM_PER_NODE:-unset} MB"
echo "Workers    : ${WORKERS} (batch_size=${BATCH_SIZE})"
echo "Cache Dir  : ${CACHE_DIR}"
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv || true

echo "[0/4] CUDA bf16 compute pre-check..."
"${PYTHON}" -u -c '
import torch
assert torch.cuda.is_available(), "CUDA not available"
props = torch.cuda.get_device_properties(0)
x = torch.randn(32, 32, device="cuda:0", dtype=torch.bfloat16)
y = (x @ x).float().sum().item()
print(f"CUDA OK: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / 1e9:.1f} GB), check={y:.2f}")
'

echo "[1/4] Checking unified chain-only manifest..."
if [[ ! -f "${CACHE_DIR}/episodes_manifest.json" ]]; then
  "${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" \
    --cache-dir "${CACHE_DIR}" \
    --chain-only \
    --pre-flight-only
else
  echo "Using existing manifest: ${CACHE_DIR}/episodes_manifest.json"
fi

# Clean up any stale incomplete tmp memmaps from aborted prior runs before launching
find "${CACHE_DIR}/shards" -maxdepth 1 -name ".*.tmp.npy" -delete 2>/dev/null || true

echo "[2/4] Launching ${WORKERS} Chain workers on allocated GPU..."
pids=()
sids=()
for sid in $(seq 0 $((WORKERS - 1))); do
  log_file="${LOG_DIR}/chain_shard_$(printf '%02d' "${sid}")_of_$(printf '%02d' "${WORKERS}").log"
  "${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" \
    --cache-dir "${CACHE_DIR}" \
    --chain-only \
    --benchmark chain \
    --num-shards "${WORKERS}" \
    --shard-id "${sid}" \
    --batch-size "${BATCH_SIZE}" \
    > "${log_file}" 2>&1 &
  pids+=($!)
  sids+=("${sid}")
  sleep 2
done

failed=0
for idx in "${!pids[@]}"; do
  pid="${pids[$idx]}"
  sid="${sids[$idx]}"
  log_file="${LOG_DIR}/chain_shard_$(printf '%02d' "${sid}")_of_$(printf '%02d' "${WORKERS}").log"
  if wait "${pid}"; then
    echo "[Worker ${sid}/${WORKERS}] Finished OK ($(tail -n 1 "${log_file}" 2>/dev/null || true))"
  else
    rc=$?
    echo "[Worker ${sid}/${WORKERS}] FAILED with exit code ${rc}! Tail of ${log_file}:" >&2
    tail -n 40 "${log_file}" >&2 || true
    failed=1
  fi
done

if (( failed != 0 )); then
  echo "ERROR: One or more Chain workers failed." >&2
  exit 1
fi

echo "[3/4] Finalizing chain-only meta.json..."
"${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" \
  --cache-dir "${CACHE_DIR}" \
  --chain-only \
  --finalize \
  --num-shards-combo 0 \
  --num-shards-chain "${WORKERS}"

echo "[4/4] Verifying 20 random Chain episodes..."
"${PYTHON}" -u - "${CACHE_DIR}" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np

cache_dir = Path(sys.argv[1])
meta = json.loads((cache_dir / "meta.json").read_text())
episodes = [e for e in meta["episodes"] if e["benchmark"] == "chain"]
assert len(episodes) == meta["summary"]["chain_episodes"] == meta["summary"]["total_episodes"]
rng = np.random.default_rng(42)
samples = [episodes[i] for i in rng.choice(len(episodes), size=min(20, len(episodes)), replace=False)]

mm_cache = {}
max_cos = -1.0
min_patch_var = float("inf")
min_time_var = float("inf")

for rec in samples:
    sf, cf = rec["shard_file"], rec["cls_shard_file"]
    if sf not in mm_cache:
        mm_cache[sf] = np.load(cache_dir / sf, mmap_mode="r")
    if cf not in mm_cache:
        mm_cache[cf] = np.load(cache_dir / cf, mmap_mode="r")
    off, ln = int(rec["offset"]), int(rec["length"])
    p = np.asarray(mm_cache[sf][off : off + ln])
    c = np.asarray(mm_cache[cf][off : off + ln])
    assert p.shape == (ln, 2, 256, 768), f"Bad patch shape {p.shape}"
    assert c.shape == (ln, 2, 768), f"Bad cls shape {c.shape}"
    assert p.dtype == np.float16 and c.dtype == np.float16
    assert np.isfinite(p).all() and np.isfinite(c).all(), f"NaN/Inf in ep_id={rec['ep_id']}"
    p_f32 = p.astype(np.float32)
    patch_var = float(p_f32.var(axis=2).min())
    time_var = float(p_f32.var(axis=0).min())
    assert patch_var > 0.0 and time_var > 0.0
    min_patch_var = min(min_patch_var, patch_var)
    min_time_var = min(min_time_var, time_var)
    v0, v1 = p_f32[:, 0, :, :], p_f32[:, 1, :, :]
    ep_cos = float(((v0 * v1).sum(axis=-1) / (np.linalg.norm(v0, axis=-1) * np.linalg.norm(v1, axis=-1) + 1e-8)).mean())
    assert ep_cos < 0.99, f"agentview vs wrist cosine >= 0.99 ({ep_cos})"
    max_cos = max(max_cos, ep_cos)

s = meta["summary"]
print(
    f"[Verify Chain-Only] Checked {len(samples)} chain episodes: PASS\n"
    f"  total_episodes={s['total_episodes']} (chain={s['chain_episodes']})\n"
    f"  total_sampled_frames={s['total_sampled_frames']:,}\n"
    f"  disk_gb={s['disk_gb']:.3f} GB\n"
    f"  min_patch_var={min_patch_var:.6f}, min_time_var={min_time_var:.6f}, max_view_cos={max_cos:.4f}"
)
PYEOF

echo "=== DONE DINOv2-reg Chain Extraction ($(date '+%Y-%m-%d %H:%M:%S %Z')) ==="

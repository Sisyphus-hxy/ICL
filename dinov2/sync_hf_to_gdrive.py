#!/usr/bin/env python3
"""Cloud-to-Cloud Sync: Hugging Face (`XiangyunHuang/icl`) -> Mounted Google Drive in Colab.

Downloads `caches/dinov2_reg_b14_s4_p4x4_liberogen` directly inside a Colab VM from
HF CDN (zero local proxy traffic), merges each 2 GiB sliced `*_patches.npy` shard
sequentially, verifies exact byte size + Blake2b-256 payload digest against each
shard's `*_meta.json`, and writes the ready-to-use 4x4 cache to Google Drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download
from numpy.lib import format as npy_format

DEFAULT_REPO_ID = "XiangyunHuang/icl"
DEFAULT_REMOTE_PREFIX = "caches/dinov2_reg_b14_s4_p4x4_liberogen"
DEFAULT_DST_DIR = Path("/content/drive/MyDrive/icl") / DEFAULT_REMOTE_PREFIX
DEFAULT_STAGE_DIR = Path("/tmp/hf_stage_dinov2")


def retry_call(fn, *, label: str, max_retries: int = 8):
    delays = [5, 15, 30, 60, 60, 60, 60, 60]
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries:
                raise
            wait_s = delays[min(attempt - 1, len(delays) - 1)]
            print(
                f"[Retry {attempt}/{max_retries}] {label} failed ({type(exc).__name__}: {exc}); sleeping {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)


def npy_header_offset(first_part_path: Path) -> int:
    with open(first_part_path, "rb") as f:
        major, minor = npy_format.read_magic(f)
        if (major, minor) == (1, 0):
            npy_format.read_array_header_1_0(f)
        elif (major, minor) == (2, 0):
            npy_format.read_array_header_2_0(f)
        else:
            npy_format._read_array_header(f, (major, minor))
        return int(f.tell())


def fetch_remote_sizes(api: HfApi, repo_id: str, remote_prefix: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in api.list_repo_tree(
        repo_id=repo_id, path_in_repo=remote_prefix, recursive=True, repo_type="dataset"
    ):
        sz = getattr(item, "size", None)
        if sz is not None:
            out[str(item.path)] = int(sz)
    return out


def download_single_file(
    *,
    repo_id: str,
    remote_path: str,
    dst_path: Path,
    stage_dir: Path,
    expected_size: Optional[int] = None,
) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.is_file() and (expected_size is None or dst_path.stat().st_size == expected_size):
        print(f"[Skip] {dst_path.name} ({dst_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return

    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    local_p = retry_call(
        lambda: hf_hub_download(
            repo_id=repo_id,
            filename=remote_path,
            repo_type="dataset",
            local_dir=str(stage_dir),
        ),
        label=remote_path,
    )
    src_p = Path(local_p)
    if expected_size is not None and src_p.stat().st_size != expected_size:
        raise RuntimeError(
            f"Downloaded size mismatch for {remote_path}: got {src_p.stat().st_size}, expected {expected_size}"
        )

    dst_tmp = dst_path.with_name(f".{dst_path.name}.tmp")
    with open(src_p, "rb") as fin, open(dst_tmp, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=32 * 1024 * 1024)
        fout.flush()
    os.replace(dst_tmp, dst_path)
    shutil.rmtree(stage_dir, ignore_errors=True)
    dt = max(time.monotonic() - t0, 1e-6)
    sz = dst_path.stat().st_size
    print(f"[Done] {remote_path.split('/')[-1]} ({sz / 1e6:.1f} MB in {dt:.1f}s, {sz/dt/1e6:.1f} MB/s)", flush=True)


def sync_hf_to_gdrive(
    *,
    repo_id: str,
    remote_prefix: str,
    dst_dir: Path,
    stage_dir: Path,
    min_free_gb: float = 70.0,
) -> None:
    assert dst_dir.parent.exists() or Path("/content/drive/MyDrive").is_dir(), (
        "Google Drive mount not found at /content/drive/MyDrive!"
    )
    dst_dir.mkdir(parents=True, exist_ok=True)

    drive_free_gb = shutil.disk_usage(dst_dir).free / 1e9
    local_free_gb = shutil.disk_usage("/tmp").free / 1e9
    print(
        f"[Preflight] Drive free={drive_free_gb:.2f} GB | Colab /tmp free={local_free_gb:.2f} GB | dst={dst_dir}",
        flush=True,
    )

    api = HfApi()
    who = api.whoami()
    print(f"[HF] Authenticated as {who.get('name')} | repo={repo_id}", flush=True)
    remote_sizes = fetch_remote_sizes(api, repo_id, remote_prefix)
    print(f"[HF] Remote files under {remote_prefix}: {len(remote_sizes)}", flush=True)

    # Calculate remaining bytes needed on Drive
    already_bytes = sum(p.stat().st_size for p in dst_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    need_gb = max(0.0, min_free_gb - already_bytes / 1e9)
    if drive_free_gb < need_gb:
        raise RuntimeError(
            f"Insufficient Google Drive space: free={drive_free_gb:.2f} GB, need>={need_gb:.2f} GB "
            f"(already present in dst: {already_bytes/1e9:.2f} GB)"
        )

    t_all = time.monotonic()

    # 1. Top-level JSONs
    for name in ("episodes_manifest.json", "meta.json", "verification_report.json", "HF_PARTS_MANIFEST.json"):
        rpath = f"{remote_prefix}/{name}"
        download_single_file(
            repo_id=repo_id,
            remote_path=rpath,
            dst_path=dst_dir / name,
            stage_dir=stage_dir,
            expected_size=remote_sizes.get(rpath),
        )

    meta = json.loads((dst_dir / "meta.json").read_text())
    parts_manifest = json.loads((dst_dir / "HF_PARTS_MANIFEST.json").read_text())

    # 2. All 14 shard metas + 14 cls.npy files
    shard_stats = sorted(meta["shard_stats"], key=lambda s: (0 if s["benchmark"] == "combination" else 1, int(s["shard_id"])))
    for s in shard_stats:
        bm, sid, nsh = s["benchmark"], int(s["shard_id"]), int(s["num_shards"])
        prefix = f"shards/{bm}_shard_{sid:02d}_of_{nsh:02d}"
        for suffix in ("_meta.json", "_cls.npy"):
            rel = f"{prefix}{suffix}"
            rpath = f"{remote_prefix}/{rel}"
            download_single_file(
                repo_id=repo_id,
                remote_path=rpath,
                dst_path=dst_dir / rel,
                stage_dir=stage_dir,
                expected_size=remote_sizes.get(rpath),
            )

    # Map expected Blake2b-256 digests from each shard's *_meta.json
    expected_blake2b: Dict[str, Optional[str]] = {}
    for s in shard_stats:
        bm, sid, nsh = s["benchmark"], int(s["shard_id"]), int(s["num_shards"])
        sm = json.loads((dst_dir / f"shards/{bm}_shard_{sid:02d}_of_{nsh:02d}_meta.json").read_text())
        expected_blake2b[Path(sm["patches_file"]).name] = sm.get("pool_stats", {}).get("blake2b_256")

    # 3. Download & merge all 14 *_patches.npy shards one shard at a time
    split_files: List[Dict[str, Any]] = parts_manifest["split_files"]
    for idx, entry in enumerate(split_files, start=1):
        out_name = entry["original_name"]
        total_bytes = int(entry["total_bytes"])
        dst_file = dst_dir / "shards" / out_name

        if dst_file.is_file() and dst_file.stat().st_size == total_bytes:
            print(f"[Skip Patch {idx}/{len(split_files)}] shards/{out_name} ({total_bytes/1e9:.2f} GB)", flush=True)
            continue

        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        part_local_paths: List[Path] = []
        for part in entry["parts"]:
            lp = retry_call(
                lambda _p=part: hf_hub_download(
                    repo_id=repo_id,
                    filename=_p["path"],
                    repo_type="dataset",
                    local_dir=str(stage_dir),
                ),
                label=part["path"],
            )
            lpath = Path(lp)
            if lpath.stat().st_size != int(part["size"]):
                raise RuntimeError(
                    f"Part size mismatch for {part['name']}: got {lpath.stat().st_size}, expected {part['size']}"
                )
            part_local_paths.append(lpath)
        dt_dl = time.monotonic() - t0

        # Stream-concatenate into Drive while verifying Blake2b-256 of the .npy data payload
        t_merge = time.monotonic()
        data_offset = npy_header_offset(part_local_paths[0])
        h_blake = hashlib.blake2b(digest_size=32)
        dst_tmp = dst_file.with_name(f".{dst_file.name}.tmp")
        written = 0
        buf_sz = 64 * 1024 * 1024
        with open(dst_tmp, "wb") as fout:
            for lp in part_local_paths:
                with open(lp, "rb") as fin:
                    while True:
                        chunk = fin.read(buf_sz)
                        if not chunk:
                            break
                        fout.write(chunk)
                        # Hash only bytes >= data_offset (matching pool_liberogen_patches.py)
                        chunk_end = written + len(chunk)
                        if chunk_end > data_offset:
                            start_in_chunk = max(0, data_offset - written)
                            h_blake.update(memoryview(chunk)[start_in_chunk:])
                        written = chunk_end
            fout.flush()

        if written != total_bytes:
            dst_tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Merged byte count mismatch for {out_name}: {written} != {total_bytes}")

        exp_hex = expected_blake2b.get(out_name)
        got_hex = h_blake.hexdigest()
        if exp_hex is not None and got_hex != exp_hex:
            dst_tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Blake2b-256 mismatch for {out_name}: got {got_hex}, expected {exp_hex}")

        os.replace(dst_tmp, dst_file)
        shutil.rmtree(stage_dir, ignore_errors=True)
        dt_merge = time.monotonic() - t_merge
        dt_tot = time.monotonic() - t0
        print(
            f"[Done Patch {idx}/{len(split_files)}] shards/{out_name} ({total_bytes/1e9:.2f} GB) | "
            f"hf_dl={dt_dl:.1f}s ({total_bytes/max(dt_dl,1e-6)/1e6:.1f} MB/s) | "
            f"drive_write={dt_merge:.1f}s ({total_bytes/max(dt_merge,1e-6)/1e6:.1f} MB/s) | "
            f"blake2b={'OK' if exp_hex else 'N/A'} | total={dt_tot:.1f}s",
            flush=True,
        )

    # 4. Final verification across all files on Google Drive
    tot_files = 0
    tot_bytes = 0
    for name in ("episodes_manifest.json", "meta.json", "verification_report.json", "HF_PARTS_MANIFEST.json"):
        p = dst_dir / name
        assert p.is_file() and p.stat().st_size > 0
        tot_files += 1
        tot_bytes += p.stat().st_size
    for s in shard_stats:
        bm, sid, nsh = s["benchmark"], int(s["shard_id"]), int(s["num_shards"])
        for suffix in ("_meta.json", "_cls.npy", "_patches.npy"):
            p = dst_dir / f"shards/{bm}_shard_{sid:02d}_of_{nsh:02d}{suffix}"
            assert p.is_file() and p.stat().st_size > 0, f"Missing {p}"
            tot_files += 1
            tot_bytes += p.stat().st_size

    wall_min = (time.monotonic() - t_all) / 60.0
    print(
        f"\n[ALL DONE] Verified {tot_files} files ({tot_bytes/1e9:.3f} GB) on Google Drive: {dst_dir} "
        f"(wall={wall_min:.1f} min)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync 4x4 DINOv2 cache from HF to mounted Google Drive in Colab.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--remote-prefix", type=str, default=DEFAULT_REMOTE_PREFIX)
    parser.add_argument("--dst-dir", type=Path, default=DEFAULT_DST_DIR)
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--min-free-gb", type=float, default=70.0)
    args = parser.parse_args()

    sync_hf_to_gdrive(
        repo_id=args.repo_id,
        remote_prefix=args.remote_prefix.strip("/"),
        dst_dir=args.dst_dir,
        stage_dir=args.stage_dir,
        min_free_gb=args.min_free_gb,
    )


if __name__ == "__main__":
    main()

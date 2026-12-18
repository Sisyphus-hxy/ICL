#!/usr/bin/env python3
"""Resumable Hugging Face Dataset Uploader for Pooled DINOv2 Patch Cache.

Follows repository conventions (`XiangyunHuang/icl`, `repo_type="dataset"`):
  - Always disables `hf_transfer` (`HF_HUB_ENABLE_HF_TRANSFER=0`) for proxy stability.
  - Mirrors local relative path under the dataset repo root, e.g.
    `caches/dinov2_reg_b14_s4_p4x4_liberogen/...`.
  - Small metadata JSONs are batched into a single commit.
  - Medium files (<= 2 GiB, e.g. `*_cls.npy`) are uploaded directly via `upload_file`.
  - Large files (> 2 GiB, e.g. `*_patches.npy`) are sliced one 2 GiB chunk at a time
    into tmpfs (`/dev/shm` by default), uploaded immediately via `upload_file` for
    per-chunk checkpointing, and deleted immediately after upload.
  - Writes per-file `<stem>_parts/MANIFEST.json` (matching `exp/CACHE_MANIFEST.json`
    schema) plus a top-level `HF_PARTS_MANIFEST.json`, then verifies exact remote file
    count and byte sizes against `list_repo_tree`.
"""

from __future__ import annotations

import os

# Must be set before importing huggingface_hub so hf_transfer stays disabled over local proxy.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOCAL_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_p4x4_liberogen"
DEFAULT_REPO_ID = "XiangyunHuang/icl"
DEFAULT_CHUNK_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB = 2,147,483,648 B


def try_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    if fn is None:
        return
    try:
        fn(fd, offset, length, advice)
    except OSError:
        pass


def fetch_remote_file_sizes(api: HfApi, repo_id: str, remote_prefix: str) -> Dict[str, int]:
    """Return `{repo_rel_path: size_bytes}` for existing files under `remote_prefix`."""
    sizes: Dict[str, int] = {}
    try:
        for item in api.list_repo_tree(
            repo_id=repo_id,
            path_in_repo=remote_prefix,
            recursive=True,
            repo_type="dataset",
        ):
            size = getattr(item, "size", None)
            path = getattr(item, "path", None)
            if path is not None and size is not None:
                sizes[str(path)] = int(size)
    except EntryNotFoundError:
        return {}
    except HfHubHTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return {}
        raise
    return sizes


def reset_hf_http_session() -> None:
    try:
        from huggingface_hub.utils._http import close_session

        close_session()
    except Exception:
        pass


def retry_call(fn, *, label: str, max_retries: int = 20):
    delays = [15, 30, 60, 60, 60, 60]
    for attempt in range(1, max_retries + 1):
        try:
            return fn()
        except HfHubHTTPError as exc:
            reset_hf_http_session()
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403, 404, 422):
                raise
            if attempt >= max_retries:
                raise
            wait_s = delays[min(attempt - 1, len(delays) - 1)]
            print(
                f"[Retry {attempt}/{max_retries}] {label} failed (HTTP {status}: {exc}); "
                f"reset HTTP session & sleeping {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)
        except Exception as exc:
            reset_hf_http_session()
            if attempt >= max_retries:
                raise
            wait_s = delays[min(attempt - 1, len(delays) - 1)]
            print(
                f"[Retry {attempt}/{max_retries}] {label} failed ({type(exc).__name__}: {exc}); "
                f"reset HTTP session & sleeping {wait_s}s...",
                flush=True,
            )
            time.sleep(wait_s)


def extract_slice_to_tmp(src_path: Path, offset: int, length: int, dst_tmp: Path) -> str:
    """Copy `[offset, offset + length)` sequentially to `dst_tmp` and return its SHA256."""
    dst_tmp.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    buf_size = 32 * 1024 * 1024  # 32 MiB
    buf = bytearray(buf_size)
    mv = memoryview(buf)
    rem = length
    pos = offset
    with open(src_path, "rb") as fin, open(dst_tmp, "wb") as fout:
        fd_in = fin.fileno()
        try_fadvise(fd_in, offset, length, getattr(os, "POSIX_FADV_SEQUENTIAL", 2))
        fin.seek(offset)
        while rem > 0:
            to_read = min(buf_size, rem)
            n = fin.readinto(mv[:to_read])
            if not n:
                raise EOFError(f"Unexpected EOF reading {src_path} at offset {pos} ({rem} bytes left)")
            chunk_view = mv[:n]
            fout.write(chunk_view)
            h.update(chunk_view)
            try_fadvise(fd_in, pos, n, getattr(os, "POSIX_FADV_DONTNEED", 4))
            pos += n
            rem -= n
        fout.flush()
    actual = dst_tmp.stat().st_size
    if actual != length:
        raise RuntimeError(f"Slice size mismatch for {dst_tmp}: got {actual}, expected {length}")
    return h.hexdigest()


def pick_tmp_dir(preferred: Optional[Path], chunk_bytes: int, fallback: Path) -> Path:
    candidates = []
    if preferred is not None:
        candidates.append(preferred)
    else:
        candidates.append(Path("/dev/shm/hf_upload_tmp"))
    candidates.append(fallback)
    need_bytes = chunk_bytes + 512 * 1024 * 1024  # chunk + 512 MiB headroom
    for cand in candidates:
        parent = cand if cand.exists() else cand.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        try:
            free = shutil.disk_usage(parent).free
            if free >= need_bytes:
                cand.mkdir(parents=True, exist_ok=True)
                return cand
        except OSError:
            continue
    raise RuntimeError(f"No temp directory with >= {need_bytes/1e9:.2f} GB free space found.")


def upload_cache(
    local_dir: Path,
    repo_id: str,
    remote_prefix: str,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    tmp_dir: Optional[Path] = None,
    stage: str = "all",
    max_retries: int = 20,
) -> Dict[str, Any]:
    local_dir = local_dir.resolve()
    assert local_dir.is_dir(), f"Missing local dir: {local_dir}"

    api = HfApi()
    who = api.whoami()
    print(
        f"[HF] Authenticated as {who.get('name')} | repo={repo_id} (dataset) | "
        f"remote_prefix={remote_prefix} | HF_HUB_ENABLE_HF_TRANSFER={os.environ.get('HF_HUB_ENABLE_HF_TRANSFER')}",
        flush=True,
    )

    all_local_files = sorted(p for p in local_dir.rglob("*") if p.is_file() and not p.name.startswith("."))
    small_json_files: List[Path] = []
    medium_files: List[Path] = []
    large_files: List[Path] = []

    for p in all_local_files:
        sz = p.stat().st_size
        if sz > chunk_bytes:
            large_files.append(p)
        elif p.suffix == ".json" and sz <= 64 * 1024 * 1024:
            small_json_files.append(p)
        else:
            medium_files.append(p)

    # Order combination before chain so smaller shards finish first
    def shard_sort_key(p: Path) -> Tuple[int, str]:
        return (0 if "combination_" in p.name else 1, p.as_posix())

    medium_files.sort(key=shard_sort_key)
    large_files.sort(key=shard_sort_key)

    tot_bytes = sum(p.stat().st_size for p in all_local_files)
    tot_parts = sum(math.ceil(p.stat().st_size / chunk_bytes) for p in large_files)
    print(
        f"[Plan] Local files={len(all_local_files)} ({tot_bytes/1e9:.2f} GB): "
        f"small_json={len(small_json_files)}, medium={len(medium_files)} "
        f"({sum(p.stat().st_size for p in medium_files)/1e9:.2f} GB), "
        f"large={len(large_files)} ({sum(p.stat().st_size for p in large_files)/1e9:.2f} GB -> {tot_parts} parts of <= {chunk_bytes/(1024**3):.1f} GiB)",
        flush=True,
    )

    remote_sizes = fetch_remote_file_sizes(api, repo_id, remote_prefix)
    print(f"[Remote] Currently {len(remote_sizes)} files present under {remote_prefix}", flush=True)

    t_start = time.monotonic()
    uploaded_bytes = 0

    # Stage 1: Batch small JSON metadata files into a single commit
    if stage in ("all", "meta_cls", "meta"):
        ops: List[CommitOperationAdd] = []
        for p in small_json_files:
            rel = p.relative_to(local_dir).as_posix()
            rpath = f"{remote_prefix}/{rel}"
            sz = p.stat().st_size
            if remote_sizes.get(rpath) == sz:
                continue
            ops.append(CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(p)))
        if ops:
            print(f"[Meta] Uploading {len(ops)} JSON metadata files in 1 commit...", flush=True)
            t0 = time.monotonic()
            retry_call(
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=f"Add metadata JSONs for {remote_prefix}",
                ),
                label=f"commit {len(ops)} metadata JSONs",
                max_retries=max_retries,
            )
            dt = max(time.monotonic() - t0, 1e-6)
            batch_bytes = sum(Path(op.path_or_fileobj).stat().st_size for op in ops)
            uploaded_bytes += batch_bytes
            for op in ops:
                remote_sizes[op.path_in_repo] = Path(op.path_or_fileobj).stat().st_size
            print(f"[Meta] Done ({batch_bytes/1e6:.1f} MB in {dt:.1f}s)", flush=True)
        else:
            print("[Meta] All JSON metadata files already uploaded, skipping.", flush=True)

    # Stage 2: Medium files (`*_cls.npy`, <= 2 GiB)
    if stage in ("all", "meta_cls", "cls"):
        for idx, p in enumerate(medium_files, start=1):
            rel = p.relative_to(local_dir).as_posix()
            rpath = f"{remote_prefix}/{rel}"
            sz = p.stat().st_size
            if remote_sizes.get(rpath) == sz:
                print(f"[CLS {idx}/{len(medium_files)}] Skip (already on HF): {rel}", flush=True)
                continue
            print(f"[CLS {idx}/{len(medium_files)}] Uploading {rel} ({sz/1e6:.1f} MB)...", flush=True)
            t0 = time.monotonic()
            retry_call(
                lambda _p=p, _rpath=rpath: api.upload_file(
                    path_or_fileobj=str(_p),
                    path_in_repo=_rpath,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Upload {_rpath}",
                ),
                label=rpath,
                max_retries=max_retries,
            )
            dt = max(time.monotonic() - t0, 1e-6)
            uploaded_bytes += sz
            remote_sizes[rpath] = sz
            print(
                f"[CLS {idx}/{len(medium_files)}] Done {rel} in {dt:.1f}s ({sz/dt/1e6:.2f} MB/s)",
                flush=True,
            )

    # Stage 3: Large files (> 2 GiB, `*_patches.npy`), sliced one 2 GiB part at a time
    split_manifests: List[Dict[str, Any]] = []
    if stage in ("all", "patches"):
        chosen_tmp = pick_tmp_dir(tmp_dir, chunk_bytes, local_dir.parent / ".hf_upload_tmp")
        print(f"[Patches] Using temporary slice dir: {chosen_tmp}", flush=True)

        # Compute total bytes remaining across all parts for ETA reporting
        remaining_patch_bytes = 0
        for p in large_files:
            rel = p.relative_to(local_dir).as_posix()
            stem_dir = f"{remote_prefix}/{p.relative_to(local_dir).parent.as_posix()}/{p.stem}_parts"
            sz = p.stat().st_size
            n_parts = math.ceil(sz / chunk_bytes)
            for i in range(n_parts):
                psz = min(chunk_bytes, sz - i * chunk_bytes)
                rpart = f"{stem_dir}/{p.name}.part_{i:02d}"
                if remote_sizes.get(rpart) != psz:
                    remaining_patch_bytes += psz

        done_patch_bytes = 0
        t_patch_start = time.monotonic()
        part_global_idx = 0

        for f_idx, p in enumerate(large_files, start=1):
            rel = p.relative_to(local_dir).as_posix()
            orig_remote = f"{remote_prefix}/{rel}"
            parent_rel = p.relative_to(local_dir).parent.as_posix()
            parts_dir_remote = f"{remote_prefix}/{parent_rel}/{p.stem}_parts"
            total_sz = p.stat().st_size
            n_parts = math.ceil(total_sz / chunk_bytes)

            parts_meta: List[Dict[str, Any]] = []
            for i in range(n_parts):
                part_global_idx += 1
                off = i * chunk_bytes
                psz = min(chunk_bytes, total_sz - off)
                pname = f"{p.name}.part_{i:02d}"
                rpart = f"{parts_dir_remote}/{pname}"
                part_entry: Dict[str, Any] = {
                    "name": pname,
                    "path": rpart,
                    "size": psz,
                }
                if remote_sizes.get(rpart) == psz:
                    print(
                        f"[Part {part_global_idx}/{tot_parts}] Skip (already on HF): {pname} ({psz/1e9:.3f} GB)",
                        flush=True,
                    )
                    parts_meta.append(part_entry)
                    continue

                tmp_slice = chosen_tmp / f"{p.stem}.{os.getpid()}.part_{i:02d}"
                try:
                    t_slice = time.monotonic()
                    sha256_hex = extract_slice_to_tmp(p, off, psz, tmp_slice)
                    dt_slice = time.monotonic() - t_slice
                    part_entry["sha256"] = sha256_hex
                    print(
                        f"[Part {part_global_idx}/{tot_parts}] Sliced {pname} ({psz/1e9:.3f} GB) in {dt_slice:.1f}s -> uploading...",
                        flush=True,
                    )
                    t_up = time.monotonic()
                    retry_call(
                        lambda _tmp=tmp_slice, _rpart=rpart: api.upload_file(
                            path_or_fileobj=str(_tmp),
                            path_in_repo=_rpart,
                            repo_id=repo_id,
                            repo_type="dataset",
                            commit_message=f"Upload {_rpart}",
                        ),
                        label=rpart,
                        max_retries=max_retries,
                    )
                    dt_up = max(time.monotonic() - t_up, 1e-6)
                    remote_sizes[rpart] = psz
                    uploaded_bytes += psz
                    done_patch_bytes += psz
                    avg_rate = done_patch_bytes / max(time.monotonic() - t_patch_start, 1e-6)
                    eta_min = max(remaining_patch_bytes - done_patch_bytes, 0) / max(avg_rate, 1.0) / 60.0
                    print(
                        f"[Part {part_global_idx}/{tot_parts}] Done {pname} in {dt_up:.1f}s "
                        f"({psz/dt_up/1e6:.2f} MB/s) | overall={done_patch_bytes/1e9:.2f}/{remaining_patch_bytes/1e9:.2f} GB "
                        f"({avg_rate/1e6:.2f} MB/s, ETA={eta_min:.1f}m)",
                        flush=True,
                    )
                finally:
                    tmp_slice.unlink(missing_ok=True)
                parts_meta.append(part_entry)

            manifest_obj = {
                "original_path": orig_remote,
                "original_name": p.name,
                "total_bytes": total_sz,
                "chunk_bytes": chunk_bytes,
                "parts_dir": parts_dir_remote,
                "parts": parts_meta,
            }
            split_manifests.append(manifest_obj)

        # Clean up empty temp dir if we created it
        try:
            chosen_tmp.rmdir()
        except OSError:
            pass

        # Commit all per-file MANIFEST.json + top-level HF_PARTS_MANIFEST.json in 1 commit
        manifest_ops: List[CommitOperationAdd] = []
        for m in split_manifests:
            m_bytes = (json.dumps(m, indent=2) + "\n").encode("utf-8")
            m_rpath = f"{m['parts_dir']}/MANIFEST.json"
            if remote_sizes.get(m_rpath) != len(m_bytes):
                manifest_ops.append(CommitOperationAdd(path_in_repo=m_rpath, path_or_fileobj=m_bytes))

        top_manifest = {
            "repo_id": repo_id,
            "remote_prefix": remote_prefix,
            "chunk_bytes": chunk_bytes,
            "split_files": split_manifests,
            "reassemble_hint": (
                "For each entry in split_files: cat <parts_dir>/<original_name>.part_* > <original_path> "
                "and verify byte size == total_bytes."
            ),
        }
        top_bytes = (json.dumps(top_manifest, indent=2) + "\n").encode("utf-8")
        top_rpath = f"{remote_prefix}/HF_PARTS_MANIFEST.json"
        if remote_sizes.get(top_rpath) != len(top_bytes):
            manifest_ops.append(CommitOperationAdd(path_in_repo=top_rpath, path_or_fileobj=top_bytes))

        if manifest_ops:
            print(f"[Manifests] Committing {len(manifest_ops)} split manifests in 1 commit...", flush=True)
            retry_call(
                lambda: api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=manifest_ops,
                    commit_message=f"Add split manifests for {remote_prefix}",
                ),
                label="commit split manifests",
                max_retries=max_retries,
            )
            print("[Manifests] Done.", flush=True)

    # Final verification against HF remote tree
    if stage == "all":
        final_remote = fetch_remote_file_sizes(api, repo_id, remote_prefix)
        expected_files: Dict[str, int] = {}
        for p in small_json_files + medium_files:
            rel = p.relative_to(local_dir).as_posix()
            expected_files[f"{remote_prefix}/{rel}"] = p.stat().st_size
        for m in split_manifests:
            for part in m["parts"]:
                expected_files[part["path"]] = int(part["size"])
            expected_files[f"{m['parts_dir']}/MANIFEST.json"] = -1  # verify presence & non-zero
        expected_files[f"{remote_prefix}/HF_PARTS_MANIFEST.json"] = -1

        missing = []
        mismatch = []
        for rpath, exp_sz in sorted(expected_files.items()):
            if rpath not in final_remote:
                missing.append(rpath)
            elif exp_sz >= 0 and final_remote[rpath] != exp_sz:
                mismatch.append((rpath, final_remote[rpath], exp_sz))
            elif exp_sz < 0 and final_remote[rpath] <= 0:
                mismatch.append((rpath, final_remote[rpath], ">0"))

        if missing or mismatch:
            raise RuntimeError(f"HF verification FAILED! missing={missing[:5]} mismatch={mismatch[:5]}")

        total_remote_bytes = sum(final_remote[k] for k in expected_files)
        wall_min = (time.monotonic() - t_start) / 60.0
        summary = {
            "status": "PASS",
            "repo_id": repo_id,
            "remote_prefix": remote_prefix,
            "verified_file_count": len(expected_files),
            "verified_total_bytes": total_remote_bytes,
            "verified_total_gb": round(total_remote_bytes / 1e9, 3),
            "uploaded_this_run_gb": round(uploaded_bytes / 1e9, 3),
            "wall_min": round(wall_min, 2),
        }
        print(
            f"\n[Verify HF] PASS! All {len(expected_files)} remote files verified under "
            f"{repo_id}/{remote_prefix} ({total_remote_bytes/1e9:.3f} GB) in {wall_min:.1f} min.",
            flush=True,
        )
        return summary

    return {"status": "PARTIAL_OK", "stage": stage, "uploaded_this_run_gb": round(uploaded_bytes / 1e9, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload pooled DINOv2 cache to Hugging Face dataset repo.")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--remote-prefix",
        type=str,
        default=None,
        help="Path inside HF dataset repo (default: relative path from repo root)",
    )
    parser.add_argument("--chunk-bytes", type=int, default=DEFAULT_CHUNK_BYTES)
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--stage", choices=["all", "meta_cls", "meta", "cls", "patches"], default="all")
    parser.add_argument("--max-retries", type=int, default=20)
    args = parser.parse_args()

    if args.remote_prefix is None:
        remote_prefix = args.local_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    else:
        remote_prefix = args.remote_prefix.strip("/")

    upload_cache(
        local_dir=args.local_dir,
        repo_id=args.repo_id,
        remote_prefix=remote_prefix,
        chunk_bytes=args.chunk_bytes,
        tmp_dir=args.tmp_dir,
        stage=args.stage,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()

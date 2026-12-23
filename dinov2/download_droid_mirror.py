#!/usr/bin/env python3
"""Resumable multi-threaded mirror downloader for the full DROID v1.0.1 dataset
(`lerobot/droid_1.0.1`, LeRobot v3.0, 95,658 episodes, 27.63M frames @ 15 Hz, ~414.7 GB).

Primary mirror: ModelScope (`https://www.modelscope.cn/datasets/lerobot/droid_1.0.1`)
Fallback mirror: HF-Mirror (`https://hf-mirror.com/datasets/lerobot/droid_1.0.1`)

Design highlights:
  - Keeps all temporary/cache files inside `<output_dir>/.download_cache` on the target disk
    so the root (`/`) partition is never filled.
  - Unsets HTTP/HTTPS/SOCKS proxy variables by default so domestic mirrors download directly.
  - Downloads in optimal order: `meta/` -> `data/` -> `videos/` (interleaved by file index
    across the 3 cameras so early episodes are usable immediately).
  - Exact byte-size verification per file + automatic retries + clean resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_ID = "lerobot/droid_1.0.1"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "droid_1.0.1"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"

PROXY_VARS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
CHUNK_FILE_RE = re.compile(r"chunk-(\d+)/file-(\d+)")


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def configure_env(output_dir: Path, keep_proxy: bool) -> None:
    if not keep_proxy:
        for k in PROXY_VARS:
            os.environ.pop(k, None)
    cache_root = output_dir / ".download_cache"
    for sub in ("modelscope", "hf", "tmp"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    os.environ["MODELSCOPE_CACHE"] = str(cache_root / "modelscope")
    os.environ["HF_HOME"] = str(cache_root / "hf")
    os.environ["TMPDIR"] = str(cache_root / "tmp")
    os.environ["HF_ENDPOINT"] = HF_MIRROR_ENDPOINT
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    # Keep progress bars quiet in parallel threads
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"


def fetch_modelscope_manifest(dataset_id: str) -> List[Dict[str, Any]]:
    from modelscope.hub.api import HubApi

    api = HubApi()
    blobs: List[Dict[str, Any]] = []
    page = 1
    page_size = 100
    while True:
        items = api.get_dataset_files(
            dataset_id,
            recursive=True,
            page_number=page,
            page_size=page_size,
        )
        if not items:
            break
        for it in items:
            if it.get("Type") == "blob":
                blobs.append(
                    {
                        "path": str(it["Path"]),
                        "size": int(it.get("Size", 0)),
                        "sha256": str(it.get("Sha256") or ""),
                    }
                )
        if len(items) < page_size:
            break
        page += 1
    return blobs


def fetch_hfmirror_manifest(dataset_id: str) -> List[Dict[str, Any]]:
    from huggingface_hub import HfApi

    api = HfApi(endpoint=HF_MIRROR_ENDPOINT)
    blobs: List[Dict[str, Any]] = []
    for entry in api.list_repo_tree(dataset_id, repo_type="dataset", recursive=True):
        size = getattr(entry, "size", None)
        if size is None:
            continue
        lfs = getattr(entry, "lfs", None)
        sha = ""
        if isinstance(lfs, dict):
            sha = str(lfs.get("sha256") or "")
        elif lfs is not None:
            sha = str(getattr(lfs, "sha256", "") or "")
        blobs.append(
            {
                "path": str(entry.path),
                "size": int(size),
                "sha256": sha,
            }
        )
    return blobs


def sort_key_for_path(path: str) -> Tuple[int, int, int, str]:
    """Download order: root/meta first, then data, then videos interleaved by (chunk, file)."""
    if "/" not in path:
        return (0, 0, 0, path)
    top = path.split("/", 1)[0]
    if top == "meta":
        # info.json & tasks.parquet first, then meta/episodes/*.parquet
        is_ep = 1 if "/episodes/" in path else 0
        m = CHUNK_FILE_RE.search(path)
        c, f = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        return (1, is_ep * 10000 + c, f, path)
    if top == "data":
        m = CHUNK_FILE_RE.search(path)
        c, f = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        return (2, c, f, path)
    if top == "videos":
        m = CHUNK_FILE_RE.search(path)
        c, f = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        return (3, c, f, path)
    return (4, 0, 0, path)


def filter_files(
    blobs: List[Dict[str, Any]],
    only: str,
    max_video_files: Optional[int] = None,
) -> List[Dict[str, Any]]:
    ordered = sorted(blobs, key=lambda b: sort_key_for_path(b["path"]))
    if only == "meta":
        selected = [b for b in ordered if "/" not in b["path"] or b["path"].startswith("meta/")]
    elif only == "data":
        selected = [b for b in ordered if b["path"].startswith("data/")]
    elif only == "videos":
        selected = [b for b in ordered if b["path"].startswith("videos/")]
    elif only == "all":
        selected = ordered
    else:
        raise ValueError(f"Unknown --only value: {only!r}")

    if max_video_files is not None:
        kept: List[Dict[str, Any]] = []
        v_cnt = 0
        for b in selected:
            if b["path"].startswith("videos/"):
                if v_cnt >= max_video_files:
                    continue
                v_cnt += 1
            kept.append(b)
        selected = kept
    return selected


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_file_valid(dst: Path, expected_size: int, expected_sha256: str, verify_sha256: bool) -> bool:
    if not dst.is_file():
        return False
    if expected_size > 0 and dst.stat().st_size != expected_size:
        return False
    if verify_sha256 and expected_sha256:
        return compute_sha256(dst) == expected_sha256
    return True


def _download_via_modelscope(dataset_id: str, rel_path: str, output_dir: Path) -> Path:
    from modelscope.hub.file_download import dataset_file_download

    p = dataset_file_download(
        dataset_id=dataset_id,
        file_path=rel_path,
        local_dir=str(output_dir),
    )
    return Path(p)


def _download_via_hfmirror(dataset_id: str, rel_path: str, output_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        repo_id=dataset_id,
        filename=rel_path,
        repo_type="dataset",
        local_dir=str(output_dir),
        endpoint=HF_MIRROR_ENDPOINT,
    )
    return Path(p)


def download_one_file(
    dataset_id: str,
    entry: Dict[str, Any],
    output_dir: Path,
    source: str,
    max_retries: int,
    verify_sha256: bool,
) -> Tuple[str, int, bool, str]:
    """Returns `(rel_path, bytes_size, was_skipped, used_source)`."""
    rel_path = entry["path"]
    expected_size = int(entry["size"])
    expected_sha256 = str(entry.get("sha256") or "")
    dst = output_dir / rel_path

    if is_file_valid(dst, expected_size, expected_sha256, verify_sha256=False):
        return rel_path, dst.stat().st_size, True, "cached"

    sources = (
        ["modelscope", "hf-mirror"]
        if source == "auto"
        else [source]
    )

    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        for src in sources:
            try:
                if dst.exists() and expected_size > 0 and dst.stat().st_size != expected_size:
                    dst.unlink(missing_ok=True)
                if src == "modelscope":
                    got = _download_via_modelscope(dataset_id, rel_path, output_dir)
                elif src == "hf-mirror":
                    got = _download_via_hfmirror(dataset_id, rel_path, output_dir)
                else:
                    raise ValueError(f"Unknown source: {src}")

                if not got.is_file():
                    raise FileNotFoundError(f"Downloaded path missing: {got}")
                actual_size = got.stat().st_size
                if expected_size > 0 and actual_size != expected_size:
                    got.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Size mismatch for {rel_path} via {src}: got {actual_size}, expected {expected_size}"
                    )
                if verify_sha256 and expected_sha256:
                    actual_sha = compute_sha256(got)
                    if actual_sha != expected_sha256:
                        got.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"SHA256 mismatch for {rel_path} via {src}: got {actual_sha[:12]} != {expected_sha256[:12]}"
                        )
                return rel_path, actual_size, False, src
            except Exception as e:
                last_err = e
                print(
                    f"[Retry {attempt}/{max_retries}] {rel_path} via {src} failed: {type(e).__name__}: {e}",
                    file=sys.stderr,
                    flush=True,
                )
        time.sleep(min(30.0, 2.0 ** attempt))

    raise RuntimeError(f"Failed to download {rel_path} after {max_retries} retries: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mirror downloader for lerobot/droid_1.0.1")
    ap.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument(
        "--source",
        choices=["modelscope", "hf-mirror", "auto"],
        default="auto",
        help="Mirror source (auto tries ModelScope first, falls back to hf-mirror.com).",
    )
    ap.add_argument(
        "--only",
        choices=["all", "meta", "data", "videos"],
        default="all",
        help="Subset of repository files to download.",
    )
    ap.add_argument("--workers", type=int, default=8, help="Concurrent download threads.")
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--max-video-files", type=int, default=None, help="Optional cap on video files (for smoke test).")
    ap.add_argument("--refresh-manifest", action="store_true", help="Re-fetch file manifest from mirror.")
    ap.add_argument("--verify-sha256", action="store_true", help="Verify SHA256 after each downloaded file.")
    ap.add_argument("--keep-proxy", action="store_true", help="Do not unset http_proxy/https_proxy.")
    args = ap.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_env(output_dir, keep_proxy=args.keep_proxy)

    manifest_path = output_dir / ".download_manifest.json"
    if manifest_path.is_file() and not args.refresh_manifest:
        manifest = json.loads(manifest_path.read_text())
        blobs = manifest["files"]
        print(
            f"[Manifest] Loaded cached manifest ({len(blobs)} files, "
            f"{manifest['total_bytes'] / 1e9:.2f} GB) from {manifest_path}",
            flush=True,
        )
    else:
        print(f"[Manifest] Fetching file list for {args.dataset_id} (source={args.source})...", flush=True)
        if args.source in ("modelscope", "auto"):
            try:
                blobs = fetch_modelscope_manifest(args.dataset_id)
                manifest_source = "modelscope"
            except Exception as e:
                if args.source == "modelscope":
                    raise
                print(f"[Manifest] ModelScope listing failed ({e}); falling back to hf-mirror.", flush=True)
                blobs = fetch_hfmirror_manifest(args.dataset_id)
                manifest_source = "hf-mirror"
        else:
            blobs = fetch_hfmirror_manifest(args.dataset_id)
            manifest_source = "hf-mirror"

        manifest = {
            "dataset_id": args.dataset_id,
            "source": manifest_source,
            "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "num_files": len(blobs),
            "total_bytes": sum(int(b["size"]) for b in blobs),
            "files": blobs,
        }
        atomic_write_json(manifest, manifest_path)
        print(
            f"[Manifest] Saved {len(blobs)} files ({manifest['total_bytes'] / 1e9:.2f} GB) via {manifest_source}.",
            flush=True,
        )

    selected = filter_files(blobs, only=args.only, max_video_files=args.max_video_files)
    total_files = len(selected)
    total_bytes = sum(int(b["size"]) for b in selected)

    # Pre-check disk space against remaining bytes to download
    already_bytes = 0
    already_files = 0
    pending: List[Dict[str, Any]] = []
    for b in selected:
        dst = output_dir / b["path"]
        if is_file_valid(dst, int(b["size"]), str(b.get("sha256") or ""), verify_sha256=False):
            already_files += 1
            already_bytes += dst.stat().st_size
        else:
            pending.append(b)

    rem_bytes = max(0, total_bytes - already_bytes)
    free_bytes = shutil.disk_usage(output_dir).free
    print(
        f"[Plan] only={args.only} | total={total_files} files ({total_bytes / 1e9:.2f} GB) | "
        f"already_done={already_files} ({already_bytes / 1e9:.2f} GB) | "
        f"remaining={len(pending)} ({rem_bytes / 1e9:.2f} GB) | "
        f"disk_free={free_bytes / 1e9:.2f} GB | workers={args.workers} | source={args.source}",
        flush=True,
    )
    if rem_bytes > free_bytes * 0.95:
        raise RuntimeError(
            f"Insufficient disk space on {output_dir}: need {rem_bytes / 1e9:.2f} GB, free {free_bytes / 1e9:.2f} GB"
        )

    if not pending:
        print("[Done] All selected files already exist and match exact byte sizes.", flush=True)
        if args.only == "all" and args.max_video_files is None:
            atomic_write_json(
                {
                    "status": "COMPLETE",
                    "dataset_id": args.dataset_id,
                    "output_dir": str(output_dir),
                    "total_files": total_files,
                    "total_bytes": total_bytes,
                    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                },
                output_dir / "download_complete.json",
            )
        return

    t0 = time.monotonic()
    done_files = already_files
    done_bytes = already_bytes
    dl_bytes = 0
    failed_files: List[Tuple[str, str]] = []
    lock = threading.Lock()
    last_log_t = t0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                download_one_file,
                args.dataset_id,
                entry,
                output_dir,
                args.source,
                args.max_retries,
                args.verify_sha256,
            ): entry
            for entry in pending
        }
        for fut in as_completed(futs):
            entry = futs[fut]
            try:
                rel_path, fsize, skipped, used_src = fut.result()
                with lock:
                    done_files += 1
                    done_bytes += fsize
                    if not skipped:
                        dl_bytes += fsize
                    now = time.monotonic()
                    if (
                        done_files == total_files
                        or done_files <= 15
                        or (now - last_log_t) >= 15.0
                        or done_files % 20 == 0
                    ):
                        dt = max(now - t0, 1e-6)
                        mbps = dl_bytes / 1e6 / dt
                        left_bytes = max(0, total_bytes - done_bytes)
                        eta_min = (left_bytes / max(dl_bytes / dt, 1.0)) / 60.0 if dl_bytes > 0 else 0.0
                        print(
                            f"[Progress] {done_files}/{total_files} files | "
                            f"{done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB "
                            f"({100.0 * done_bytes / max(total_bytes, 1):.1f}%) | "
                            f"{mbps:.1f} MB/s | ETA {eta_min:.1f} min | last={rel_path} ({used_src})",
                            flush=True,
                        )
                        last_log_t = now
            except Exception as e:
                with lock:
                    failed_files.append((entry["path"], str(e)))
                    print(f"[ERROR] {entry['path']}: {e}", file=sys.stderr, flush=True)

    elapsed = time.monotonic() - t0
    avg_mbps = dl_bytes / 1e6 / max(elapsed, 1e-6)
    print(
        f"[Summary] Done {done_files}/{total_files} files ({done_bytes / 1e9:.2f} GB) in "
        f"{elapsed / 60.0:.2f} min (avg {avg_mbps:.1f} MB/s). Failed: {len(failed_files)}",
        flush=True,
    )
    if failed_files:
        atomic_write_json({"failed": failed_files}, output_dir / "download_failed.json")
        sys.exit(1)

    if args.only == "all" and args.max_video_files is None:
        atomic_write_json(
            {
                "status": "COMPLETE",
                "dataset_id": args.dataset_id,
                "output_dir": str(output_dir),
                "total_files": total_files,
                "total_bytes": total_bytes,
                "elapsed_min": round(elapsed / 60.0, 2),
                "avg_mb_per_sec": round(avg_mbps, 2),
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            },
            output_dir / "download_complete.json",
        )


if __name__ == "__main__":
    main()

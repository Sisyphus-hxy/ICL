"""Collect state/action-only demonstrations from the two official LIBERO-Gen training splits."""

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from urllib.parse import quote

import h5py
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
BPP = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "oracle_gt"))
import tasks

DATA = HERE / "outputs/training_records"


class RangeFile(io.RawIOBase):
    """Read pinned HDF5 byte ranges through a bounded block cache, without fetching camera arrays."""

    block = 262144

    def __init__(self, url, size):
        self.url, self.size = url, size
        self.pos = 0
        self.cache = OrderedDict()
        self.session = requests.Session()
        self.link = None

    def close(self):
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def chunk(self, block):
        if block in self.cache:
            self.cache.move_to_end(block)
            return self.cache[block]
        first = block * self.block
        last = min(first + self.block, self.size) - 1
        for attempt in range(5):
            try:
                if not self.link:
                    resp = self.session.get(
                        self.url,
                        params={"download": "true"},
                        allow_redirects=False,
                        stream=True,
                        timeout=(8, 20),
                    )
                    with resp:
                        resp.raise_for_status()
                        self.link = resp.headers.get("Location", self.url)
                with self.session.get(
                    self.link,
                    headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(8, 20),
                ) as r:
                    r.raise_for_status()
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range", "").lower()
                        != f"bytes {first}-{last}/{self.size}"
                    ):
                        raise OSError("Source did not return requested HDF5 byte range")
                    buf = r.content
                    if len(buf) != last - first + 1:
                        raise OSError("Short HDF5 range")
                break
            except (OSError, requests.RequestException):
                self.link = None
                if attempt == 4:
                    raise
                time.sleep(1 + attempt)
        self.cache[block] = buf
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return buf

    def readinto(self, buffer):
        start = self.pos
        remaining = min(len(buffer), self.size - self.pos)
        while remaining > 0:
            block, offset = divmod(self.pos, self.block)
            chunk = self.chunk(block)
            n = min(len(chunk) - offset, remaining)
            buffer[self.pos - start : self.pos - start + n] = chunk[offset : offset + n]
            remaining -= n
            self.pos += n
        return self.pos - start


def inventory():
    rows = []
    for suite, split in tasks.SEEN_SPLITS.items():
        m = json.loads((BPP / "logs" / ("data-" + suite[:-5] + "-manifest.json")).read_text())
        for a in sorted(m["artifacts"], key=lambda a: a["rfilename"]):
            path = Path(a["rfilename"])
            if path.parent.name != split or not path.name.endswith("_demo.hdf5"):
                continue
            name = path.name[:-10]
            if not tasks.bddl_path(suite, name).exists():
                raise FileNotFoundError(tasks.bddl_path(suite, name))
            rows.append(
                dict(
                    suite=suite,
                    task=name,
                    revision=m["revision"],
                    size=a["size"],
                    url="https://huggingface.co/datasets/"
                    + m["repo"]
                    + "/resolve/"
                    + m["revision"]
                    + "/"
                    + quote(a["rfilename"]),
                )
            )
    return rows


def fetch(item):
    row, limit = item
    root = DATA / row["suite"] / row["task"]
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "source.json"
    if marker.exists() and json.loads(marker.read_text()).get("limit") == limit:
        return
    local = tasks.unseen_hdf5(row["suite"], row["task"])
    src = local if local.is_file() else RangeFile(row["url"], row["size"])
    selected = []
    try:
        with h5py.File(src, "r") as f:
            # A fixed ordering for every task; read a few extra episodes only if
            # success or initial-state uniqueness leaves fewer than the requested count.
            seen = set()
            data = f["data"]
            for i in range(len(data)):
                arr_path = root / "source" / ("demo_%02d.npz" % i)
                if arr_path.exists():
                    with np.load(arr_path) as cached:
                        seen.add(hashlib.sha256(cached["init_state"].tobytes()).digest())
                    selected.append(i)
                    if len(selected) >= limit:
                        break
                    continue
                ep = data[f"demo_{i}"]
                if not (ep["dones"][-1] and ep["rewards"][-1] > 0):
                    continue
                st = ep["states"][0]
                digest = hashlib.sha256(st.tobytes()).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                arrays = {
                    key: ep[path][:]
                    for key, path in [
                        ("actions", "actions"),
                        ("eef_pos", "obs/ee_pos"),
                        ("eef_ori", "obs/ee_ori"),
                        ("gripper", "obs/gripper_states"),
                    ]
                }
                arr_path.parent.mkdir(exist_ok=True)
                with arr_path.with_suffix(".tmp").open("wb") as tmp:
                    np.savez_compressed(tmp, init_state=st, **arrays)
                arr_path.with_suffix(".tmp").replace(arr_path)
                selected.append(i)
                if len(selected) >= limit:
                    break
    finally:
        if isinstance(src, RangeFile):
            src.close()
    if len(selected) < 2:
        raise ValueError("Fewer than two original successful episodes: " + row["task"])
    marker.with_suffix(".tmp").write_text(
        json.dumps(dict(**row, limit=limit, episodes=selected), indent=2)
    )
    marker.with_suffix(".tmp").replace(marker)
    print("fetched", row["suite"], row["task"], len(selected), flush=True)


def geometry(row):
    from prepare_bpp import L, native_env

    root = DATA / row["suite"] / row["task"]
    marker = root / "manifest.json"
    source = json.loads((root / "source.json").read_text())
    if (
        marker.exists()
        and json.loads(marker.read_text()).get("source_episodes") == source["episodes"]
    ):
        return
    env = native_env(row["suite"], row["task"])
    rows = []
    repeated = []
    try:
        geometries = []
        for i in source["episodes"]:
            with np.load(root / "source" / ("demo_%02d.npz" % i)) as rec:
                L.reset_to_state(env, rec["init_state"])
                L_names = list(env.env.obj_body_id.keys())
                # Match the ten settle steps used by prepare_bpp on extracted states.
                from prepare_bpp import settle

                settle(env.env)
                pose = L.all_body_poses(env.env, L_names)
                if any(
                    (np.linalg.norm(pose[:, :3] - other[:, :3], axis=1) <= 1e-4).all()
                    and (np.abs((pose[:, 3:] * other[:, 3:]).sum(1)) >= np.cos(0.001 / 2)).all()
                    for other in geometries
                ):
                    repeated.append(i)
                    continue
                geometries.append(pose)
                name = "layout_%02d/demo" % i
                target = root / (name + ".npz")
                target.parent.mkdir(exist_ok=True)
                np.savez_compressed(
                    target,
                    success=True,
                    body_names=L_names,
                    init_obj_poses=pose,
                    eef_poses=np.c_[rec["eef_pos"], L.axis_angle_to_quat(rec["eef_ori"])],
                    actions=rec["actions"],
                    grip_cmd=rec["actions"][:, 6],
                    gripper=rec["gripper"],
                )
            rows.append(
                dict(
                    name=name,
                    layout=name.split("/")[0],
                    episode="demo_%d" % i,
                    procedure="demo",
                    source=source["url"],
                )
            )
    finally:
        env.close()
    if len(rows) < 2:
        raise ValueError("Insufficient independent successful layouts: " + row["task"])
    out = dict(
        stack="native",
        suite=row["suite"],
        task=row["task"],
        episodes=rows,
        rejected=repeated,
        source_episodes=source["episodes"],
    )
    marker.with_suffix(".tmp").write_text(json.dumps(out, indent=2))
    marker.with_suffix(".tmp").replace(marker)
    print("prepared", row["suite"], row["task"], len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "geometry"])
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--task")
    p.add_argument(
        "--available-only", action="store_true", help="Prepare geometry for completed downloads"
    )
    a = p.parse_args()
    rows = [r for r in inventory() if not a.task or r["task"] == a.task]
    if a.available_only:
        if a.stage != "geometry":
            p.error("--available-only is for geometry preparation")
        rows = [r for r in rows if (DATA / r["suite"] / r["task"] / "source.json").exists()]
    if not rows:
        raise ValueError("Empty official training inventory")
    errors = []
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [
            (
                r,
                pool.submit(fetch, (r, a.episodes))
                if a.stage == "fetch"
                else pool.submit(geometry, r),
            )
            for r in rows
        ]
        for r, j in jobs:
            try:
                j.result()
            except Exception as exc:
                errors.append(r["task"])
                print(
                    "failed",
                    r["task"],
                    type(exc).__name__,
                    str(exc).split("?")[0][:200],
                    flush=True,
                )
    if errors:
        raise SystemExit("Incomplete tasks: " + ", ".join(errors))

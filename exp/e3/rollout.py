"""Run paired native action-chunk policies on E2's exact official cases and resets."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import numpy as np
import torch
from e2.common import read, write, sha, DATA, OUT as E2, ROOT
from e2.predict import initial_geometry
from e2.data import difference
from .data import Episodes, OUT, policy_key
from .model import E3
from .egl import device_index
from .rpc import Worker
from .teachers import cf_env

EVAL = OUT / "evaluation"
METHODS = ("native", "identity", "transfer")
SWAPS = ("identity_swap", "transfer_swap")
RELEASE_METHODS = ("native_release", "identity_release", "transfer_release")


def plan():
    records = []
    pairs = set()
    for key, n in read(E2 / "evaluation/plans.json")["tasks"]:
        jp = E2 / "evaluation" / key / "job.json"
        job = read(jp)
        episodes = {
            r["name"]: r
            for r in read(ROOT / job["source"] / "manifest.json")["episodes"]
        }

        def eid(name):
            return (
                key
                + "/"
                + (
                    name
                    if job["benchmark"] == "external"
                    else str(episodes[name]["episode"])
                )
            )

        assert len(job["cases"]) == n
        for i, case in enumerate(job["cases"]):
            if job["benchmark"] != "external":
                pairs.add((eid(case["donor"]), eid(case["query"])))
            records.append(
                dict(
                    job=key,
                    index=i,
                    eid=eid(case["donor"]),
                    swap=eid(case["swapped_donor"]),
                    **{f: v for f, v in case.items() if f != "cadence"},
                )
            )
    with (DATA / "roles/test_pairs.csv").open() as f:
        assert pairs == set(map(tuple, csv.reader(f)))
    return records


def load_e3(alignment, transfer):
    model = E3().cuda().requires_grad_(False).eval()
    ck = torch.load(transfer, map_location="cpu", weights_only=True)
    assert ck["alignment_sha"] == sha(alignment)
    model.load_state_dict(
        torch.load(alignment, map_location="cpu", weights_only=True)["model"]
    )
    model.transfer.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def run_family(records, cf, release=False):
    from .bpp import BPP

    data = Episodes()
    alignment = OUT / "stage_a/model.pt"
    transfer = OUT / "stage_b/transfer.pt"
    run_id = sha(alignment) + sha(transfer)
    model = load_e3(alignment, transfer)
    groups = {}
    for r in records:
        if r["job"].startswith("cf/") == cf:
            groups.setdefault(r["job"], []).append(r)
    native = None
    sims = []
    sim_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    sim_env["MUJOCO_EGL_DEVICE_ID"] = str(
        device_index(os.environ["E3_CF_GPU" if cf else "CUDA_VISIBLE_DEVICES"])
    )
    if cf:
        native = Worker(
            ROOT.parent / "ContextFlow/.venv/bin/python",
            "cf_release" if release else "cf",
            cf_env(),
        )
        sim_env.pop("LIBERO_CONFIG_PATH", None)
    last = None
    try:
        if release and not (OUT / "validation/cf_release.json").exists():
            from .parity import verify_release

            write(OUT / "validation/cf_release.json", verify_release(data, native))
        for job_id, cases in groups.items():
            path = E2 / "evaluation" / job_id / "job.json"
            job = read(path)
            src = ROOT / job["source"]
            external = job["benchmark"] == "external"
            methods = (
                RELEASE_METHODS if release else METHODS + (SWAPS if external else ())
            )

            def dest(case, method):
                return EVAL / job_id / case["leaf"] / (method + ".npz")

            def done(case, method):
                p = dest(case, method)
                if p.exists():
                    with np.load(p) as f:
                        return str(f["run_id"]) == run_id
                return False

            if all(done(c, m) for c in cases for m in methods):
                continue
            key = "spatial" if external else policy_key(job_id)
            if not cf and last != key:
                native = BPP(key)
            last = key
            n = len(cases)
            while len(sims) < n:
                sims.append(
                    Worker(
                        ROOT.parent / "xvla/env/libero/bin/python"
                        if cf
                        else sys.executable,
                        "cf_sim" if cf else "bpp_sim",
                        sim_env,
                    )
                )
            demos = {}
            latents = {}
            manifest = {r["name"]: r for r in read(src / "manifest.json")["episodes"]}
            for c in cases:
                selected = [(c["donor"], c["eid"])]
                if not release:
                    selected.append((c["swapped_donor"], c["swap"]))
                for name, eid in selected:
                    if name in latents:
                        continue
                    assert data.jobs[eid]["split"] == (
                        "external" if external else "test"
                    )
                    latents[name] = model.encoder(
                        torch.tensor(data.feature(eid), device="cuda")[None].float()
                    )
                    if release:
                        continue
                    if cf:
                        demos[name] = torch.from_numpy(
                            native.call("native", [data.teacher_demo(eid)]).copy()
                        )
                    else:
                        source = (
                            (manifest[name]["source"], 0)
                            if external
                            else data.teacher_demo(eid)
                        )
                        demos[name] = native.native(*source)
            for method in methods:
                pending = [not done(c, method) for c in cases]
                if not any(pending):
                    continue
                memory = []
                active = pending.copy()
                observations = []
                identities = []
                for s, c in zip(sims, cases):
                    s.send("reset", str(path), c["index"])
                for s in sims[:n]:
                    obs, ident = s.receive()
                    observations.append(obs)
                    identities.append(ident)
                if method == "native_release":
                    native.call(
                        "set_demos", [data.teacher_demo(c["eid"]) for c in cases]
                    )
                else:
                    for c in cases:
                        d = c["donor"]
                        if method == "native":
                            mem = demos[d]
                        else:
                            delta = difference(
                                initial_geometry(src, d),
                                initial_geometry(src, c["query"]),
                            )
                            z = latents[
                                c["swapped_donor"] if method.endswith("_swap") else d
                            ]
                            g = (
                                torch.tensor(delta, device="cuda")[None]
                                if method.startswith("transfer")
                                else None
                            )
                            mem = model.memory(key, z, g)
                        memory.append(mem[0])
                    lengths = torch.tensor(
                        [len(x) for x in memory], device=memory[0].device
                    )
                    mem = torch.nn.utils.rnn.pad_sequence(memory, batch_first=True)
                    mask = (
                        torch.arange(mem.shape[1], device=mem.device)[None]
                        >= lengths[:, None]
                    )
                    if cf:
                        mem = mem.cpu().numpy()
                    if release:
                        native.call("set_release_memory", mem)
                total = [0] * n
                traces = [
                    dict(actions=[], poses=[], clearance=[], lifted=[]) for c in cases
                ]
                count = 0
                # Fixed lanes (including finished episodes) keep each pair's noise identical across arms.
                while any(active):
                    seed = (
                        int.from_bytes(
                            hashlib.sha256((job_id + str(count)).encode()).digest()[:4],
                            "little",
                        )
                        % 2**30
                    )
                    if release:
                        chunks = native.call(
                            "original_actions",
                            observations,
                            seed,
                            active,
                            method != "native_release",
                        )[:, :5]
                    elif cf:
                        chunks = native.call("actions", mem, observations, seed)[:, :5]
                    else:
                        torch.manual_seed(seed)
                        chunks = native.actions(
                            mem, native.observations(observations), mask
                        )[:, :12]
                    if not np.isfinite(chunks).all():
                        raise ValueError("Invalid predicted chunk")
                    for i in range(n):
                        if active[i]:
                            actions = chunks[i, : cases[i]["budget"] - total[i]]
                            sims[i].send("advance", actions)
                    for i in range(n):
                        if not active[i]:
                            continue
                        obs, success, poses, clearance, lifted = sims[i].receive()
                        observations[i] = obs
                        steps = len(poses)
                        total[i] += steps
                        trace = traces[i]
                        for name, arr in zip(
                            trace, (chunks[i, :steps], poses, clearance, lifted)
                        ):
                            trace[name].append(arr)
                        if success or total[i] >= cases[i]["budget"]:
                            target = dest(cases[i], method)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
                            np.savez_compressed(
                                tmp,
                                **{k: np.concatenate(v) for k, v in trace.items()},
                                success=success,
                                initial_hash=identities[i],
                                run_id=run_id,
                                chunk_calls=count + 1,
                                donor=cases[i]["swapped_donor"]
                                if method.endswith("_swap")
                                else cases[i]["donor"],
                            )
                            tmp.replace(target)
                            active[i] = False
                    count += 1
                print(job_id, method, total, flush=True)
    finally:
        for s in sims:
            s.close()
        if cf and native:
            native.close()


def run_release():
    # The native deployment serves one lane at a time. The two GPUs run
    # disjoint task lists, each with an independent renderer and model.
    workers = []
    try:
        for half, gpu in enumerate(
            (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["E3_CF_GPU"]), start=1
        ):
            workers.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "e3.rollout",
                        "--family",
                        "cf_release",
                        "--release-half",
                        str(half),
                    ],
                    env=dict(os.environ, E3_CF_GPU=gpu, CUDA_VISIBLE_DEVICES=gpu),
                )
            )
        for worker in workers:
            if worker.wait():
                raise RuntimeError("Native ContextFlow rollout failed")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["cf", "bpp", "cf_release"])
    p.add_argument("--release-half", type=int, choices=[1, 2])
    p.add_argument("--job", help="Evaluate one benchmark/suite/task from the E2 plan")
    a = p.parse_args()
    records = plan()
    if a.release_half:
        if a.family != "cf_release":
            p.error("--release-half requires --family cf_release")
        jobs = list(
            dict.fromkeys(r["job"] for r in records if r["job"].startswith("cf/"))
        )
        selected = set(np.array_split(jobs, 2)[a.release_half - 1])
        records = [r for r in records if r["job"] in selected]
    if a.job:
        if not a.family:
            p.error("--job requires --family")
        records = [
            r
            for r in records
            if r["job"] == a.job and r["job"].startswith("cf/") == (a.family != "bpp")
        ]
        if not records:
            p.error("Job is absent from the selected family or shard")
    if a.family == "cf_release" and not a.release_half and not a.job:
        run_release()
    elif a.family:
        run_family(records, a.family != "bpp", release=a.family == "cf_release")
    else:
        EVAL.mkdir(parents=True, exist_ok=True)
        write(EVAL / "cases.json", records)
        with (EVAL / "cf.log").open("a") as f:
            cf = subprocess.Popen(
                [sys.executable, "-u", "-m", "e3.rollout", "--family", "cf"],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
            try:
                run_family(records, False)
                if cf.wait():
                    raise RuntimeError("CF rollout failed; see cf.log")
                run_release()
            finally:
                if cf.poll() is None:
                    cf.terminate()
                    cf.wait()


if __name__ == "__main__":
    main()

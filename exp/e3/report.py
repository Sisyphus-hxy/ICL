"""Score sealed action rollouts, join exact E0 rows and bootstrap the task-level paired effect."""

from collections import defaultdict
from functools import lru_cache
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from e2.common import B1, DATA, OUT as E2, ROOT, read, sha, table, write
from e2.score import csv_rows, reference_clearance, gt_plan, pose_metrics
from e2.predict import initial_geometry
from e2.data import difference
from .data import OUT, Episodes, policy_key
from .model import E3
from .rollout import EVAL, METHODS, RELEASE_METHODS, SWAPS, plan


def charts():
    for stage in ("stage_a", "stage_b"):
        base = OUT / stage
        curve = csv_rows(base / "curve.csv")
        x = [int(r["step"]) for r in curve]
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        field = "train" if stage == "stage_a" else "train_loss"
        for k in ("cf", "spatial", "chain"):
            pts = [r for r in curve if r["policy"] == k]
            if pts:
                a.scatter(
                    [int(r["step"]) for r in pts],
                    [float(r[field]) for r in pts],
                    label=k,
                    s=18,
                )
        a.set_ylabel(
            "Normalized memory MSE" if stage == "stage_a" else "Native action loss"
        )
        for k in ("cf", "spatial"):
            b.plot(x, [float(r[k]) for r in curve], label=k)
        b.set_ylabel(
            "Validation memory MSE"
            if stage == "stage_a"
            else "(Residual on − off) / off"
        )
        if stage == "stage_b":
            b.axhline(0, color="black", lw=0.75)
        for axis, title in [
            (a, "Training (logged updates)"),
            (b, "Held-out validation tasks"),
        ]:
            axis.set(xlabel="Optimizer updates", title=title)
            axis.legend()
        fig.savefig(base / "curve.png", dpi=160)
        plt.close(fig)


def collect(include_release=True):
    e0 = {
        (r["benchmark"], r["suite"], r["task"], r["kind"], r["donor"], r["query"]): r
        for r in csv_rows(E2 / "evaluation/pair_results.csv")
        if r["method"] == "e0"
    }
    run_id = sha(OUT / "stage_a/model.pt") + sha(OUT / "stage_b/transfer.pt")
    legacy = {
        r["name"]: float(r["object_min_clearance_m"])
        for r in csv_rows(B1.parent / "procedural_demos/outputs/demo_stats.csv")
        if r["task"] == "obstacle"
    }
    rows = []
    for c in plan():
        b, s, t = c["job"].split("/")
        key = (b, s, t, c["kind"], c["donor"], c["query"])
        base = e0.pop(key)
        assert int(base["budget"]) == c["budget"]
        shared = dict(
            group=base["group"],
            task=t,
            kind=c["kind"],
            donor=c["donor"],
            query=c["query"],
            budget=c["budget"],
        )
        rows.append(
            dict(
                **shared,
                method="e0",
                success=int(base["success"]),
                steps=int(base["steps"]),
                position_mm=1000 * float(base["executed_pos_m"]),
                clearance_m=base["clearance_m"],
                fidelity=base["procedure_fidelity"],
                presented_fidelity=None,
                first_chunk_rms_vs_identity=None,
                first_chunk_rms_vs_correct=None,
                gripper_ever_closed=None,
                first_close_error_mm=None,
            )
        )
        job = read(E2 / "evaluation" / c["job"] / "job.json")
        src = ROOT / job["source"]
        path = EVAL / c["job"] / c["leaf"]
        with np.load(src / (c["query"] + ".npz")) as q:
            gt = gt_plan(q["eef_poses"], q["grip_cmd"])
            closed = np.flatnonzero(q["grip_cmd"] > 0)
            target_close = q["eef_poses"][closed[0], :3] if len(closed) else None
        hashes = set()
        first = {}
        arms = (
            METHODS
            + (SWAPS if b == "external" else ())
            + (RELEASE_METHODS if b == "cf" and include_release else ())
        )
        for name in arms:
            with np.load(path / (name + ".npz")) as f:
                poses = f["poses"]
                acts = f["actions"]
                assert str(f["run_id"]) == run_id and acts.shape == (len(poses), 7)
                assert (
                    len(acts) <= c["budget"]
                    and np.isfinite(acts).all()
                    and np.isfinite(poses).all()
                )
                hashes.add(str(f["initial_hash"]))
                first[name] = acts[: 5 if b == "cf" else 12].copy()
                ok = int(f["success"])
                steps = len(acts)
                assert ok or steps == c["budget"]
                metrics = pose_metrics(gt_plan(poses, acts[:, 6]), gt)
                closed = np.flatnonzero(acts[:, 6] > 0)
                close_error = (
                    float(1000 * np.linalg.norm(poses[closed[0], :3] - target_close))
                    if len(closed) and target_close is not None
                    else None
                )
                clearance = correct = presented = None
                if b == "external":
                    refs = reference_clearance(src, job["stack"], c["query"], legacy)
                    selected = f["clearance"][f["lifted"].astype(bool)]
                    clearance = float(selected.min()) if len(selected) else None
                    nearest = (
                        min(refs, key=lambda k: abs(refs[k] - clearance))
                        if clearance is not None and clearance > 0
                        else None
                    )
                    correct = int(ok and nearest == c["query"].split("/")[1])
                    presented = int(ok and nearest == str(f["donor"]).split("/")[1])
                rows.append(
                    dict(
                        **shared,
                        method=name,
                        success=ok,
                        steps=steps,
                        position_mm=metrics["pos_m"] * 1000,
                        clearance_m=clearance,
                        fidelity=correct,
                        presented_fidelity=presented,
                        first_chunk_rms_vs_identity=None,
                        first_chunk_rms_vs_correct=None,
                        gripper_ever_closed=int(bool(len(closed))),
                        first_close_error_mm=close_error,
                    )
                )
        if len(hashes) != 1:
            raise ValueError(f"Initial observation drift: {key}")

        def rms(a, b):
            n = min(len(first[a]), len(first[b]))
            return float(np.mean((first[a][:n] - first[b][:n]) ** 2) ** 0.5)

        for row in rows[-len(first) :]:
            name = row["method"]
            baseline = "identity_release" if name in RELEASE_METHODS else "identity"
            row["first_chunk_rms_vs_identity"] = rms(name, baseline)
            if name.endswith("_swap"):
                row["first_chunk_rms_vs_correct"] = rms(name, name.split("_")[0])
    assert not e0
    return rows


def summarize(rows, by):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in by)].append(r)
    out = []
    for key, v in groups.items():
        fid = [int(r["fidelity"]) for r in v if r["fidelity"] not in (None, "")]
        out.append(
            dict(
                **dict(zip(by, key)),
                pairs=len(v),
                successes=sum(r["success"] for r in v),
                rate=np.mean([r["success"] for r in v]),
                fidelity=sum(fid) if fid else None,
                mean_position_mm=np.mean([r["position_mm"] for r in v]),
            )
        )
    return out


def effects(rows, release=True):
    by = defaultdict(dict)
    for r in rows:
        by[r["group"], r["task"], r["kind"], r["query"], r["donor"]][r["method"]] = r
    out = []
    for g in [*sorted({r["group"] for r in rows}), "Official pooled"]:
        tasks = defaultdict(list)
        for (grp, t, *_), ms in by.items():
            if grp == g or (g == "Official pooled" and grp != "Procedure"):
                suffix = "_release" if release and grp == "CF" else ""
                tasks[grp, t].append(
                    ms["transfer" + suffix]["success"]
                    - ms["identity" + suffix]["success"]
                )
        d = np.concatenate(list(tasks.values()))
        means = np.array([np.mean(v) for v in tasks.values()])
        rng = np.random.default_rng(319)
        boot = rng.choice(means, (20000, len(means)), replace=True).mean(1)
        nonzero = means[means != 0]
        observed = abs(means.sum()) - 1e-12
        if len(nonzero) <= 16:
            null = np.zeros(1)
            for value in nonzero:
                null = np.concatenate((null + value, null - value))
            p_value = float(np.mean(np.abs(null) >= observed))
        else:
            signs = rng.choice([-1, 1], (100000, len(nonzero)))
            p_value = (1 + np.sum(np.abs(signs @ nonzero) >= observed)) / (
                1 + len(signs)
            )
        out.append(
            dict(
                group=g,
                cf_configuration=("release" if release else "fp32_cache")
                if g in ("CF", "Official pooled")
                else None,
                tasks=len(tasks),
                pairs=len(d),
                wins=int((d == 1).sum()),
                losses=int((d == -1).sum()),
                ties=int((d == 0).sum()),
                delta_pp=100 * d.mean(),
                task_macro_delta_pp=100 * means.mean(),
                nonzero_tasks=len(nonzero),
                task_sign_flip_p_two_sided=p_value,
                macro_low_pp=np.quantile(boot, 0.025) * 100,
                macro_high_pp=np.quantile(boot, 0.975) * 100,
            )
        )
    return out


@torch.no_grad()
def residual_diagnostics(records):
    data = Episodes()
    torch.set_num_threads(2)
    model = E3().eval()
    model.load_state_dict(
        torch.load(OUT / "stage_a/model.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    ck = torch.load(OUT / "stage_b/transfer.pt", map_location="cpu", weights_only=True)
    assert ck["alignment_sha"] == sha(OUT / "stage_a/model.pt")
    model.transfer.load_state_dict(ck["model"])

    @lru_cache(maxsize=64)
    def encode(eid):
        return model.encoder(torch.from_numpy(data.feature(eid)).float()[None])

    rows = []
    for c in records:
        job = read(E2 / "evaluation" / c["job"] / "job.json")
        src = ROOT / job["source"]
        k = policy_key(c["job"])
        z = encode(c["eid"])
        g = torch.from_numpy(
            difference(
                initial_geometry(src, c["donor"]), initial_geometry(src, c["query"])
            )
        )[None]
        y = model.transfer(z, g)
        m0 = model.adapters[k](z)
        m1 = model.adapters[k](y)
        rows.append(
            dict(
                job=c["job"],
                kind=c["kind"],
                donor=c["donor"],
                query=c["query"],
                geometry_l2=float(g.norm()),
                relative_latent_shift=float((y - z).norm() / z.norm()),
                relative_memory_shift=float(
                    (m1 - m0).norm()
                    / (m0 - model.adapters[k].mean).norm().clamp_min(1e-8)
                ),
            )
        )
    return rows


def provenance():
    cf = ROOT.parent / "ContextFlow/checkpoints/ContextFlow/ContextFlow_run1/19999"
    policies = [
        ROOT.parent / f"bpp/checkpoints/liberogen_{suite}_behavior_prompting.ckpt"
        for suite in ("spatial_combination", "goal_chain")
    ]
    files = [
        *policies,
        *sorted(p for p in cf.rglob("*") if p.is_file()),
        E2 / "phase1/model.pt",
        E2 / "split.json",
        E2 / "cache/inventory.json",
        DATA / "roles/train_pairs.csv",
        DATA / "roles/test_pairs.csv",
        OUT / "stage_a/model.pt",
        OUT / "stage_b/transfer.pt",
    ]
    write(
        OUT / "provenance.json",
        dict(
            weights_and_data_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
            jepa=read(E2 / "cache/inventory.json")["signature"],
            stage_a=read(OUT / "stage_a/fit.json"),
            stage_b=read(OUT / "stage_b/fit.json"),
            selected_updates={
                "alignment": torch.load(
                    OUT / "stage_a/model.pt", map_location="cpu", weights_only=True
                )["step"],
                "transfer": torch.load(
                    OUT / "stage_b/transfer.pt", map_location="cpu", weights_only=True
                )["step"],
            },
            contextflow={
                "restored_parameter_dtype": "float32",
                "training_compute_dtype": "float32",
                "release_model_config": "ContextFlow",
                "release_compute_dtype": "bfloat16",
                "release_inference_batch": 1,
                "release_demo_slots": 160,
                "release_valid_demo_slots": 128,
                "flow_steps": 10,
                "executed_chunk": 5,
            },
            stage_a_optimizer={
                "name": "AdamW",
                "encoder_lr": 1e-4,
                "adapter_lr": 0.002,
                "seed": 43,
            },
            stage_b_optimizer={
                "name": "AdamW",
                "transfer_lr": 0.002,
                "BPP_batch": 4,
                "CF_batch": 2,
                "pair_seed": 135,
            },
            common_optimizer={
                "grad_accumulation": 1,
                "max_grad_norm": 1,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "schedule": "constant",
            },
        ),
    )


def main():
    charts()
    rows = collect()
    provenance()
    table(EVAL / "residual_diagnostics.csv", residual_diagnostics(plan()))
    groups = summarize(rows, ("group", "method"))
    allowed = {
        "CF": (48, (*METHODS, *RELEASE_METHODS)),
        "BPP Spatial": (60, METHODS),
        "BPP Chain": (60, METHODS),
        "Procedure": (6, (*METHODS, *SWAPS)),
    }
    assert {(r["group"], r["method"], r["pairs"]) for r in groups} == {
        (group, method, count)
        for group, (count, arms) in allowed.items()
        for method in ("e0", *arms)
    }
    paired = effects(rows) + [
        r
        for r in effects(rows, release=False)
        if r["group"] in ("CF", "Official pooled")
    ]
    table(EVAL / "pair_results.csv", rows)
    table(EVAL / "group_results.csv", groups)
    table(EVAL / "task_results.csv", summarize(rows, ("group", "task", "method")))
    table(EVAL / "paired_changes.csv", paired)
    table(
        EVAL / "procedure_results.csv", [r for r in rows if r["group"] == "Procedure"]
    )
    failures = []
    for g in ("CF", "BPP Spatial", "BPP Chain", "Procedure"):
        for method in METHODS + (RELEASE_METHODS if g == "CF" else ()):
            v = [
                r
                for r in rows
                if r["group"] == g and r["method"] == method and not r["success"]
            ]
            if v:
                close_errors = [
                    r["first_close_error_mm"]
                    for r in v
                    if r["first_close_error_mm"] is not None
                ]
                failures.append(
                    dict(
                        group=g,
                        method=method,
                        failed=len(v),
                        median_first_close_error_mm=np.median(close_errors)
                        if close_errors
                        else None,
                        budget_exhausted=sum(r["steps"] == r["budget"] for r in v),
                        never_closed=sum(not r["gripper_ever_closed"] for r in v),
                        mean_position_mm=np.mean([r["position_mm"] for r in v]),
                    )
                )
    table(EVAL / "failure_diagnostics.csv", failures)
    write(
        EVAL / "verified.json",
        dict(
            official_pairs=168,
            procedure_pairs=6,
            archived_e0=174,
            actual_rollouts=len(rows) - 174,
            release_cf_rollouts=sum(r["method"] in RELEASE_METHODS for r in rows),
            identical_initial_sensor_hashes=True,
            all_actions_finite=True,
            identical_pair_budgets=True,
        ),
    )
    for r in groups:
        print(r["group"], r["method"], r["successes"], "/", r["pairs"])
    print(paired)


if __name__ == "__main__":
    main()

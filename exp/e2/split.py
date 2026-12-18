"""Derive task holdouts entirely within the vetted RGB training role."""

from collections import defaultdict
import hashlib
import numpy as np
from behavior_transfer.manifest import (
    task_aliases,
    language_id,
    geom_key,
    distances,
    XYZ_TOL,
    ANGLE_TOL,
)
from .common import DATA, OUT, read, write, sha


def main():
    eligible = {r["id"] for r in read(DATA / "roles/train_episodes.json")}
    rows = {r["id"]: r for r in read(DATA / "episodes.json") if r["id"] in eligible}
    tasks = {
        "/".join(r[k] for k in ("benchmark", "suite", "task")): r
        for r in read(DATA / "tasks.json")
    }
    keys = sorted({i.rsplit("/", 1)[0] for i in eligible})
    # Prefer independent task definitions over source primitives reused by numerous composites.
    # This ranking uses provenance only, before viewing any reconstruction results.
    aliases_by = {k: task_aliases(tasks[k]) for k in keys}
    references = {}
    for k in keys:
        meta = tasks[k]["procedure_metadata"]
        references[k] = {
            language_id(v)
            for v in [meta.get("actions_from", "")]
            + [g.get("task", "") for g in (meta.get("grasps_from") or {}).values()]
            if v
        }

    def rank(k):
        collateral = sum(
            bool(aliases_by[k] & (references[h] | aliases_by[h]))
            for h in keys
            if h != k
        )
        return collateral, hashlib.sha256(("E2-7/" + k).encode()).digest()

    chosen = []
    for suite in sorted({k.rsplit("/", 1)[0] for k in keys}):
        ks = [k for k in keys if k.startswith(suite + "/")]
        if len(ks) < 3:
            continue
        ks.sort(key=rank)
        chosen.extend(ks[: max(1, round(len(ks) * 0.12))])
    aliases = set().union(*(task_aliases(tasks[k]) for k in chosen))
    valkeys = {k for k in keys if aliases & task_aliases(tasks[k])}
    val = sorted(i for i in eligible if i.rsplit("/", 1)[0] in valkeys)

    def action_ids(r):
        return {
            s
            for s in [
                r.get(k)
                for k in (
                    "action_sha256",
                    "replay_action_sha256",
                    "stock_filtered_action_sha256",
                )
            ]
            if s
        }

    held_actions = set().union(*(action_ids(rows[i]) for i in val))

    def geometries(r):
        for v in (r, r.get("lerobot_view", {})):
            if v.get("initial") is not None:
                yield geom_key(v["names"], v["initial"])

    held = defaultdict(list)
    for i in val:
        for ns, g in geometries(rows[i]):
            held[ns].append(g)
    held = {ns: np.stack(g) for ns, g in held.items()}
    train = []
    excluded = {}
    for i in sorted(eligible - set(val)):
        key = i.rsplit("/", 1)[0]
        meta = tasks[key]["procedure_metadata"]
        parents = [meta.get("actions_from", "")] + [
            g.get("task", "") for g in (meta.get("grasps_from") or {}).values()
        ]
        if any(language_id(x) in aliases for x in parents):
            excluded[i] = "validation source task"
            continue
        if action_ids(rows[i]) & held_actions:
            excluded[i] = "validation action sequence"
            continue
        duplicate = False
        for ns, g in geometries(rows[i]):
            if ns in held:
                xyz, a = distances(held[ns], g)
                duplicate |= bool(((xyz <= XYZ_TOL) & (a <= ANGLE_TOL)).any())
        if duplicate:
            excluded[i] = "validation initial geometry"
        else:
            train.append(i)
    assert (
        not set(train) & set(val) and not {k.rsplit("/", 1)[0] for k in train} & valkeys
    )
    write(
        OUT / "split.json",
        dict(
            train=train,
            val=val,
            val_tasks=sorted(valkeys),
            excluded=excluded,
            train_role_sha=sha(DATA / "roles/train_episodes.json"),
            pair_sha=sha(DATA / "roles/train_pairs.csv"),
        ),
    )
    print(
        "train",
        len(train),
        "validation",
        len(val),
        "held tasks",
        sorted(valkeys),
        "excluded",
        len(excluded),
    )


if __name__ == "__main__":
    main()

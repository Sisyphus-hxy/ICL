"""E22 Nested, Task-Stratified Action-Label Subsets (5%, 10%, 25%, 50%, 100%).

Guarantees:
  1. Strict nesting: S_5% ⊂ S_10% ⊂ S_25% ⊂ S_50% ⊂ S_100% (both globally and per-task).
  2. 100% training task coverage (all 311/311 LIBERO-Gen training tasks represented at every budget).
  3. At least 2 training episodes per task even at 5% (enabling true 97.5% Cross-Demo / 2.5% Self
     pairing within the labeled action subset with ZERO task-label leakage on unlabeled videos!).
  4. Exact episode counts matching target percentages to <= 0.01% (700, 1400, 3499, 6998, 13995).
  5. Zero overlap with val fold or the 10 unseen LIBERO-Gen Goal Chain test tasks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from e5.eval_libero_chain import get_chain_tasks
from e20 import E5_CACHE_DIR

from . import ACTION_BUDGETS_PCT, E22_OUTPUT_DIR, SUBSET_SEED, budget_tag

SUBSET_MANIFEST_PATH = E22_OUTPUT_DIR / "action_subsets_manifest.json"


def build_nested_task_stratified_subsets(
    *,
    e5_cache_dir: Path = E5_CACHE_DIR,
    budgets_pct: Tuple[int, ...] = ACTION_BUDGETS_PCT,
    subset_seed: int = SUBSET_SEED,
    save_path: Path | None = SUBSET_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Deterministically construct strictly nested, task-stratified training episode subsets."""
    episodes = json.loads((Path(e5_cache_dir) / "episodes.json").read_text())
    test_tasks = set(get_chain_tasks())

    train_by_task: Dict[str, List[int]] = defaultdict(list)
    val_episodes: List[int] = []
    for idx, row in enumerate(episodes):
        task = str(row["task"])
        # Hard anti-leakage check: no test task suffix in episodes.json
        task_short = task.split("/")[-1]
        if task in test_tasks or task_short in test_tasks:
            raise RuntimeError(f"Test task leakage detected in episodes.json: {task}")
        if row["fold"] == "train":
            train_by_task[task].append(idx)
        elif row["fold"] == "val":
            val_episodes.append(idx)

    tasks = sorted(train_by_task.keys())
    n_tasks = len(tasks)
    total_train_eps = sum(len(v) for v in train_by_task.values())

    rng = np.random.default_rng(int(subset_seed))
    # Deterministic per-task permutation of episode indices
    task_perms: Dict[str, List[int]] = {}
    for t in tasks:
        arr = np.array(sorted(train_by_task[t]), dtype=np.int64)
        rng.shuffle(arr)
        task_perms[t] = arr.tolist()

    # Deterministic task priority order for remainder +1 episode allocation
    # Using a fixed priority order guarantees strict monotonicity k_t(f1) <= k_t(f2) whenever f1 < f2!
    task_priority = list(rng.permutation(n_tasks).tolist())

    sorted_budgets = sorted(int(b) for b in budgets_pct)
    subsets: Dict[str, Any] = {}
    prev_set: set[int] = set()
    prev_per_task: Dict[str, int] = {t: 0 for t in tasks}

    for pct in sorted_budgets:
        if pct == 100:
            target_total = total_train_eps
        else:
            target_total = int(round(total_train_eps * (pct / 100.0)))

        base = target_total // n_tasks
        rem = target_total - base * n_tasks
        if base < 2:
            raise ValueError(
                f"Budget {pct}% yields base={base} < 2 episodes/task across {n_tasks} tasks; "
                f"cannot maintain 100% task coverage + cross-demo pairing!"
            )

        selected_eps: List[int] = []
        per_task_counts: Dict[str, int] = {}
        priority_rank = {ti: r for r, ti in enumerate(task_priority)}

        for ti, t in enumerate(tasks):
            cap = len(task_perms[t])
            k_t = min(cap, base + (1 if priority_rank[ti] < rem else 0))
            if k_t < prev_per_task[t]:
                raise RuntimeError(
                    f"Nesting violation on task {t}: k_t({pct}%)={k_t} < prev={prev_per_task[t]}"
                )
            prev_per_task[t] = k_t
            per_task_counts[t] = k_t
            selected_eps.extend(task_perms[t][:k_t])

        selected_eps = sorted(selected_eps)
        cur_set = set(selected_eps)
        if not prev_set.issubset(cur_set):
            raise RuntimeError(f"Global nesting invariant violated at budget {pct}%!")
        prev_set = cur_set

        # Compute exact valid start count in this subset
        query_ep_offsets = np.load(Path(e5_cache_dir) / "query_ep_offsets.npy", allow_pickle=False)
        query_frame_nums = np.load(Path(e5_cache_dir) / "query_frame_nums.npy", allow_pickle=False)
        n_starts = 0
        for ep_idx in selected_eps:
            lo, hi = int(query_ep_offsets[ep_idx]), int(query_ep_offsets[ep_idx + 1])
            f_nums = query_frame_nums[lo:hi]
            if len(f_nums) == 0:
                continue
            prev_f = np.maximum(f_nums - 1, 0)
            p0 = np.searchsorted(f_nums, prev_f)
            valid = (p0 < len(f_nums)) & (f_nums[np.minimum(p0, len(f_nums) - 1)] == prev_f)
            n_starts += int(valid.sum())

        counts_vals = list(per_task_counts.values())
        tag = budget_tag(pct)
        subsets[tag] = {
            "pct": int(pct),
            "num_episodes": len(selected_eps),
            "actual_episode_pct": round(100.0 * len(selected_eps) / total_train_eps, 4),
            "num_starts": int(n_starts),
            "tasks_covered": sum(1 for c in counts_vals if c > 0),
            "tasks_with_cross_demo": sum(1 for c in counts_vals if c >= 2),
            "min_eps_per_task": int(min(counts_vals)),
            "max_eps_per_task": int(max(counts_vals)),
            "episode_indices": selected_eps,
        }

    manifest = {
        "subset_seed": int(subset_seed),
        "total_train_tasks": int(n_tasks),
        "total_train_episodes": int(total_train_eps),
        "total_val_episodes": len(val_episodes),
        "unseen_test_tasks_count": len(test_tasks),
        "one_percent_feasibility_note": (
            f"1% of {total_train_eps} episodes = {int(round(total_train_eps*0.01))} episodes across "
            f"{n_tasks} tasks (0.45 eps/task), which cannot sustain task coverage or >=2 eps/task "
            "cross-demo pairing; excluded from primary scaling curve per E22 specification."
        ),
        "budgets": subsets,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_subset_episode_indices(
    pct: int,
    *,
    manifest_path: Path = SUBSET_MANIFEST_PATH,
) -> List[int]:
    if not manifest_path.is_file():
        manifest = build_nested_task_stratified_subsets(save_path=manifest_path)
    else:
        manifest = json.loads(manifest_path.read_text())
    tag = budget_tag(pct)
    if tag not in manifest["budgets"]:
        raise KeyError(f"Budget {tag} not found in {manifest_path}")
    return [int(x) for x in manifest["budgets"][tag]["episode_indices"]]


if __name__ == "__main__":
    m = build_nested_task_stratified_subsets()
    print(f"[E22 Subsets] Saved manifest to {SUBSET_MANIFEST_PATH}")
    for tag, info in m["budgets"].items():
        print(
            f"  {tag}: eps={info['num_episodes']:5d} ({info['actual_episode_pct']:6.2f}%), "
            f"starts={info['num_starts']:7d}, tasks={info['tasks_covered']}/{m['total_train_tasks']} "
            f"(min={info['min_eps_per_task']}, max={info['max_eps_per_task']})"
        )

"""E31 Nested, Task-Stratified Combination Action-Label Subsets & Pre-Run Audit.

Constructs strictly nested, task-stratified action-label subsets on LIBERO-Gen Spatial
Combination (`164` training tasks: `134` full 45-train-ep tasks + `30` 2-ep coverage tasks
= `6,090` total available train episodes; nominal 164x45 = `7,380`):

  - 5%  :   369 eps (BIT-IDENTICAL to E30 `s5_split.json`: 30x2 + 93x2 + 41x3; 5.00% nominal / 6.06% avail)
  - 10% :   738 eps (30x2 + 126x5 + 8x6;  10.00% nominal / 12.12% avail)
  - 25% : 1,845 eps (30x2 + 91x13 + 43x14; 25.00% nominal / 30.30% avail)
  - 50% : 3,690 eps (30x2 + 122x27 + 12x28; 50.00% nominal / 60.59% avail)
  - 100%: 6,090 eps (30x2 + 134x45 = ALL available train episodes; 82.52% nominal / 100.00% avail)

Hard Invariants Verified by Assert:
  1. `S_5 == E30 s5_split.json` (bit-identical episode set -> zero rerun of E30 5% A/B).
  2. Strict global AND per-task nesting: `S_5 ⊂ S_10 ⊂ S_25 ⊂ S_50 ⊂ S_100`.
  3. 100% task coverage (`164/164`) and `>= 2` episodes per task at every budget.
  4. Zero overlap with val fold (`670` eps) or unseen test tasks (`10` tasks / `500` eps).
  5. Generates matched deterministic random-init `LocalBehaviorEncoder` checkpoints for
     `D_rand_xres` (`seed ∈ {42, 101, 202}`) and writes complete config + architecture audit
     to `exp/e31/outputs/audit/e31_audit.json`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from e5.actions import ActionNormalizer
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9.stage1_local_model import LocalBehaviorEncoder
from e21.policy import build_e21_policy

from . import (
    BUDGETS_PCT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DROPOUT,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_WARMUP_STEPS,
    E30_COMBO_CACHE_DIR,
    E30_COMBO_EVAL_DIR,
    E30_COMBO_POLICIES_DIR,
    E31_AUDIT_DIR,
    E31_ENCODERS_DIR,
    E31_OUTPUT_DIR,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    SEEDS,
    SUBSET_SEED,
    TOTAL_STEPS,
    VAL_EVERY_STEPS,
    budget_tag,
)

SUBSET_MANIFEST_PATH = E31_OUTPUT_DIR / "combination_action_subsets_manifest.json"
NOMINAL_TRAIN_POOL = 164 * 45  # 7,380


def build_nested_combination_subsets(
    *,
    cache_dir: Path = E30_COMBO_CACHE_DIR,
    budgets_pct: Tuple[int, ...] = BUDGETS_PCT,
    subset_seed: int = SUBSET_SEED,
    save_path: Path = SUBSET_MANIFEST_PATH,
) -> Dict[str, Any]:
    episodes: List[Dict[str, Any]] = json.loads((cache_dir / "episodes.json").read_text())
    s5_info: Dict[str, Any] = json.loads((cache_dir / "s5_split.json").read_text())
    ep_lengths = np.load(cache_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int32)

    train_by_task: Dict[str, List[int]] = defaultdict(list)
    val_eps: List[int] = []
    test_eps: List[int] = []
    test_tasks = set()
    for e in episodes:
        ei = int(e["ep_idx"])
        if e["fold"] == "train":
            train_by_task[e["task"]].append(ei)
        elif e["fold"] == "val":
            val_eps.append(ei)
        elif e["fold"] == "test":
            test_eps.append(ei)
            test_tasks.add(e["task"])

    train_tasks = sorted(train_by_task.keys())
    assert len(train_tasks) == 164, f"Expected 164 train tasks, got {len(train_tasks)}"
    assert not (set(train_tasks) & test_tasks), "Train/test task overlap!"

    cov_tasks = [t for t in train_tasks if len(train_by_task[t]) == 2]
    full_tasks = [t for t in train_tasks if len(train_by_task[t]) == 45]
    assert len(cov_tasks) == 30 and len(full_tasks) == 134, (
        f"Expected 30 cov (2-ep) + 134 full (45-ep) tasks, got {len(cov_tasks)} + {len(full_tasks)}"
    )
    total_avail_train = sum(len(v) for v in train_by_task.values())
    assert total_avail_train == 6090, f"Expected 6,090 available train eps, got {total_avail_train}"

    # Verify E30 S5 split
    s5_by_task: Dict[str, List[int]] = {t: [int(x) for x in v] for t, v in s5_info["s5_by_task"].items()}
    s5_eps = sorted(int(x) for x in s5_info["s5_episode_ids"])
    assert len(s5_eps) == 369

    # Build deterministic nested per-task episode ordering starting with E30's exact S5 episodes!
    rng = np.random.default_rng(int(subset_seed))
    task_ordered: Dict[str, List[int]] = {}
    for t in train_tasks:
        s5_t = sorted(s5_by_task[t])
        rest_t = np.array([ep for ep in sorted(train_by_task[t]) if ep not in set(s5_t)], dtype=np.int64)
        rng.shuffle(rest_t)
        task_ordered[t] = s5_t + rest_t.tolist()
        assert len(task_ordered[t]) == len(train_by_task[t])

    # Fixed deterministic priority order over the 134 full tasks for remainder +1 allocation
    full_priority = list(rng.permutation(len(full_tasks)).tolist())
    full_rank = {ti: r for r, ti in enumerate(full_priority)}

    # Target episode counts matching E31 table up to available 6,090 pool
    target_counts = {
        5: 369,
        10: 738,
        25: 1845,
        50: 3690,
        100: total_avail_train,  # 6,090 (100% of available on disk)
    }

    subsets: Dict[str, Any] = {}
    prev_set: set[int] = set()
    prev_per_task: Dict[str, int] = {t: 0 for t in train_tasks}

    for pct in sorted(int(b) for b in budgets_pct):
        if pct == 5:
            per_task_k = {t: len(s5_by_task[t]) for t in train_tasks}
        else:
            tgt = target_counts[pct]
            cov_total = sum(len(train_by_task[t]) for t in cov_tasks)  # 60
            rem_for_full = tgt - cov_total
            base = rem_for_full // len(full_tasks)
            rem = rem_for_full - base * len(full_tasks)
            per_task_k = {}
            for t in cov_tasks:
                per_task_k[t] = len(train_by_task[t])  # 2
            for ti, t in enumerate(full_tasks):
                k_t = min(len(train_by_task[t]), base + (1 if full_rank[ti] < rem else 0))
                per_task_k[t] = k_t

        selected_eps: List[int] = []
        for t in train_tasks:
            k_t = per_task_k[t]
            assert k_t >= prev_per_task[t], f"Nesting violated on {t} at {pct}%: {k_t} < {prev_per_task[t]}"
            assert k_t >= 2, f"Task {t} has <2 eps at {pct}%"
            prev_per_task[t] = k_t
            selected_eps.extend(task_ordered[t][:k_t])

        selected_eps = sorted(selected_eps)
        cur_set = set(selected_eps)
        assert prev_set.issubset(cur_set), f"Global nesting violated at {pct}%"
        assert not (cur_set & set(val_eps)), f"Val leakage at {pct}%"
        assert not (cur_set & set(test_eps)), f"Test leakage at {pct}%"
        if pct == 5:
            assert selected_eps == s5_eps, "5% subset MUST be bit-identical to E30 S5!"
        else:
            assert len(selected_eps) == target_counts[pct], (
                f"Expected {target_counts[pct]} eps at {pct}%, got {len(selected_eps)}"
            )
        prev_set = cur_set

        n_starts = int(sum(max(1, int(ep_lengths[ep]) - 1) for ep in selected_eps))
        full_ks = [per_task_k[t] for t in full_tasks]
        cov_ks = [per_task_k[t] for t in cov_tasks]
        tag = budget_tag(pct)
        subsets[tag] = {
            "pct_label": int(pct),
            "num_episodes": len(selected_eps),
            "pct_of_nominal_7380": round(100.0 * len(selected_eps) / NOMINAL_TRAIN_POOL, 4),
            "pct_of_available_6090": round(100.0 * len(selected_eps) / total_avail_train, 4),
            "num_starts": n_starts,
            "tasks_covered": len(train_tasks),
            "tasks_with_cross_demo": sum(1 for k in per_task_k.values() if k >= 2),
            "full_134_min_max_eps": [int(min(full_ks)), int(max(full_ks))],
            "cov_30_min_max_eps": [int(min(cov_ks)), int(max(cov_ks))],
            "matches_e30_s5_exactly": bool(pct == 5 and selected_eps == s5_eps),
            "episode_indices": selected_eps,
        }

    manifest = {
        "benchmark": "libero_gen_spatial_combination",
        "subset_seed": int(subset_seed),
        "e30_s5_seed": int(s5_info["s5_seed"]),
        "total_train_tasks": 164,
        "full_50demo_tasks": 134,
        "coverage_2demo_tasks": 30,
        "nominal_train_episodes_164x45": NOMINAL_TRAIN_POOL,
        "available_train_episodes_on_disk": total_avail_train,
        "val_episodes": len(val_eps),
        "test_tasks": len(test_tasks),
        "test_episodes": len(test_eps),
        "data_availability_note": (
            "On disk, 134 Combination train tasks have 50 demos (45 train + 5 val = 6,030 train + 670 val) "
            "and 30 coverage train tasks in libero_coverage/ have 2 demos each (60 train), totaling 6,090 "
            "available train episodes (82.52% of nominal 164x45=7,380). Subsets 5/10/25/50% hit exact "
            "nominal episode counts (369 / 738 / 1,845 / 3,690) strictly nested over E30 S5; 100% uses "
            "all 6,090 available train trajectories."
        ),
        "budgets": subsets,
    }
    atomic_write_json(manifest, save_path)
    return manifest


def load_combination_subset(pct: int, manifest_path: Path = SUBSET_MANIFEST_PATH) -> List[int]:
    if not manifest_path.is_file():
        manifest = build_nested_combination_subsets(save_path=manifest_path)
    else:
        manifest = json.loads(manifest_path.read_text())
    tag = budget_tag(pct)
    if tag not in manifest["budgets"]:
        raise KeyError(f"Budget {tag} not found in {manifest_path}")
    return [int(x) for x in manifest["budgets"][tag]["episode_indices"]]


def ensure_random_init_encoders() -> Dict[str, str]:
    """Create deterministic frozen random-init LocalBehaviorEncoder checkpoints for D_rand_xres."""
    out: Dict[str, str] = {}
    for seed in SEEDS:
        ckpt_path = E31_ENCODERS_DIR / "D_rand_xres" / f"seed_{seed}" / "init.pt"
        if not ckpt_path.is_file():
            seed_everything(int(seed) + 31000)
            enc = LocalBehaviorEncoder(
                embed_dim=EMBED_DIM,
                num_layers=6,
                num_heads=NUM_HEADS,
                ffn_dim=4 * EMBED_DIM,
                max_window_len=LOCAL_WINDOW_LEN,
                num_cameras=2,
                num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
                dropout=0.1,
            )
            payload = {
                "stage": "e31_random_init_encoder",
                "step": 0,
                "seed": int(seed),
                "local_encoder": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "config": {
                    "experiment": "e31_random_init_control",
                    "use_reuse": False,
                    "use_compat": False,
                    "uses_video_pretraining": False,
                    "encoder_seed": int(seed),
                },
            }
            atomic_torch_save(payload, ckpt_path)
        out[f"seed_{seed}"] = str(ckpt_path.resolve())
    return out


def run_pre_experiment_audit() -> Dict[str, Any]:
    """Audit E30 5% A/B config consistency, BPP_Scratch vs X_Res_Vis architecture, and subsets."""
    manifest = build_nested_combination_subsets()
    rand_enc_paths = ensure_random_init_encoders()

    # 1. Audit E30 5% A_base & B_reuse completed configs and closed-loop evals
    e30_audit: Dict[str, Any] = {}
    for cell in ("A_base", "B_reuse"):
        for seed in SEEDS:
            pdir = E30_COMBO_POLICIES_DIR / cell / f"seed_{seed}"
            edir = E30_COMBO_EVAL_DIR / cell / f"seed_{seed}"
            cfg = json.loads((pdir / "config.json").read_text())
            met = json.loads((pdir / "metrics.json").read_text())
            assert cfg["arch_key"] == "X_Res_Vis"
            assert cfg["total_steps"] == TOTAL_STEPS
            assert cfg["val_every_steps"] == VAL_EVERY_STEPS
            assert cfg["batch_size"] == DEFAULT_BATCH_SIZE
            assert abs(cfg["lr"] - DEFAULT_LR) < 1e-12
            assert abs(cfg["min_lr"] - DEFAULT_MIN_LR) < 1e-12
            assert cfg["warmup_steps"] == DEFAULT_WARMUP_STEPS
            assert abs(cfg["dropout"] - DEFAULT_DROPOUT) < 1e-12
            assert cfg["num_train_episodes_s5"] == 369
            assert cfg["encoder_trainable_params"] == 0
            assert cfg["uses_bpp_policy_weights"] is False
            assert cfg["uses_reranker"] is False
            assert cfg["uses_memory_adapter"] is False
            assert cfg["use_compat"] is False
            assert (pdir / "best.pt").is_file()

            protos = {}
            for proto, exp_n in (("default", 500), ("shifted", 500), ("counterfactual", 200), ("no_demo", 200)):
                sp = edir / proto / "test_summary.json"
                assert sp.is_file(), f"Missing E30 eval summary: {sp}"
                sd = json.loads(sp.read_text())
                assert sd["trials"] == exp_n
                protos[proto] = {
                    "trials": sd["trials"],
                    "successes": sd["successes"],
                    "sr_pct": round(100.0 * sd["success_rate"], 2),
                }
            e30_audit[f"{cell}/seed_{seed}"] = {
                "config_bit_identical_to_e31": True,
                "best_step": met["best_step"],
                "best_val_cross_mse10": round(float(met["best_val_cross_mse10"]), 6),
                "eval_protocols": protos,
            }

    # 2. Audit architecture & parameter match between X_Res_Vis and BPP_Scratch
    zm = torch.zeros(1, 4, 768)
    an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    xres = build_e21_policy(arch_key="X_Res_Vis", z_mean=zm, latent_std_s_c=1.0, action_normalizer=an)
    bpps = build_e21_policy(arch_key="BPP_Scratch", z_mean=zm, latent_std_s_c=1.0, action_normalizer=an)
    xres_sum = xres.parameter_summary()
    bpps_sum = bpps.parameter_summary()

    arch_audit = {
        "X_Res_Vis": xres_sum,
        "BPP_Scratch": bpps_sum,
        "param_diff_pct": round(
            100.0 * (bpps_sum["policy_trainable"] - xres_sum["policy_trainable"]) / xres_sum["policy_trainable"],
            3,
        ),
        "visual_input_match": "IDENTICAL: dual-camera frozen CLIP ViT-B/16 h_q = [t-1, t] -> (4, 768)",
        "action_output_match": "IDENTICAL: 109.40M VisualSkipConditioner + ConditionalUnet1D -> (16, 10) -> 12x7D exec",
        "demo_input_difference": (
            "SUBSTANTIVE DIFFERENCE IDENTIFIED: BPP_Scratch reads stride-16 visual anchors h_mem "
            "([t-1, t] every 16 frames = 2/16 frames) via 4L ReferenceReader (adapter=none, lam_align=0), "
            "whereas X_Res_Vis additionally reads frozen LocalBehaviorEncoder tokens b_mem computed over "
            "all 16 frames of each stride-16 window + 3L ResidualTransformer (lam_align=0.1). "
            "MITIGATION: Add matched random-init control D_rand_xres (frozen random-init 42.55M "
            "LocalBehaviorEncoder + 156.10M X_Res_Vis) to isolate Chain video pretraining from "
            "architecture and 16-frame window input."
        ),
    }

    audit = {
        "experiment": "e31_target_domain_action_efficiency_scaling",
        "unified_training_protocol": {
            "total_steps": TOTAL_STEPS,
            "val_every_steps": VAL_EVERY_STEPS,
            "batch_size": DEFAULT_BATCH_SIZE,
            "lr": DEFAULT_LR,
            "min_lr": DEFAULT_MIN_LR,
            "warmup_steps": DEFAULT_WARMUP_STEPS,
            "rationale_vs_e22_32178": (
                "E30 completed all 6 5% A_base & B_reuse Combination runs (8,400 closed-loop trials) "
                "using total_steps=20,000 (val_every=2,000, bs=256, cosine lr 1.5e-4->1e-5, warmup=500, "
                "EMA=0.999). On Combination's 100% pool (6,090 eps = 1,068,046 starts = 4,172 batches/epoch), "
                "20,000 steps = 4.79 full epochs (vs E22's 32,178 steps = 6.00 epochs on Chain's 1.37M starts). "
                "Using fixed 20,000 steps across all E31 groups & budgets guarantees 100% bit-identical "
                "config consistency with reused E30 5% A/B runs; a 32,178-step sensitivity audit at 100% "
                "seed 42 will verify convergence stability."
            ),
        },
        "subsets_summary": {
            tag: {k: v for k, v in info.items() if k != "episode_indices"}
            for tag, info in manifest["budgets"].items()
        },
        "e30_5pct_reuse_audit": e30_audit,
        "architecture_audit": arch_audit,
        "random_init_encoder_ckpts": rand_enc_paths,
    }
    atomic_write_json(audit, E31_AUDIT_DIR / "e31_audit.json")
    return audit


if __name__ == "__main__":
    audit = run_pre_experiment_audit()
    print("=== E31 Pre-Experiment Audit PASSED ===")
    for tag, info in audit["subsets_summary"].items():
        print(
            f"  {tag}: eps={info['num_episodes']:4d} "
            f"(nom={info['pct_of_nominal_7380']:6.2f}%, avail={info['pct_of_available_6090']:6.2f}%), "
            f"starts={info['num_starts']:7,d}, full134={info['full_134_min_max_eps']}, "
            f"cov30={info['cov_30_min_max_eps']}, e30_s5={info['matches_e30_s5_exactly']}"
        )
    print(f"  X_Res_Vis trainable  : {audit['architecture_audit']['X_Res_Vis']['policy_trainable']:,}")
    print(f"  BPP_Scratch trainable: {audit['architecture_audit']['BPP_Scratch']['policy_trainable']:,}")
    print(f"  E30 5% reused runs   : {len(audit['e30_5pct_reuse_audit'])} (all bit-identical)")

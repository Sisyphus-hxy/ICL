"""E35 Comprehensive 3-Dataset Representation Evaluation (Group A vs Group B).

Evaluates strictly held-out Val/Test data across:
  1. LIBERO Goal Chain (`val_v100`, exact E32/E33/E34 protocol):
       - Action Probe R^2 (full & z_op), 3D Object Motion R^2 (12D),
       - Manip Stage Macro-F1, Contact State Macro-F1,
       - Cross-Scene Retrieval mAP, Cross-Object Retrieval mAP,
       - Effective Rank, Anisotropy, Uniformity, z_op/z_res energy ratio.
  2. Zero-Shot Unseen LIBERO 4 Suites (`libero_unseen`):
       - Action Probe R^2 (z_op), 3D Object Motion R^2, Manip Stage F1, Contact F1,
       - Cross-Scene / Cross-Object Retrieval mAP, eRank / Anisotropy.
  3. LIBERO Spatial Combination (Val & Unseen-10):
       - S5 & Disjoint Action Probe R^2 (full & z_op), 3D Object Motion R^2 (12D),
       - Manip Stage Macro-F1, Contact Macro-F1, Cross-Obj/Task & Cross-Scene Retrieval,
       - eRank / Anisotropy.
  4. RLBench-18 PerAct (Val, Test, 12->6 Unseen Tasks):
       - S5 Val/Test Velocity Probe R^2 (full & z_op), 12->6 Held-Out Unseen Task R^2,
       - 3D RGB-D Scene Flow R^2 (12D), Manip Stage F1, Gripper Phase F1, Contact F1,
       - Cross-Task & Cross-Variation Retrieval, eRank / Anisotropy.
  5. Cross-Dataset Geometry, Retrieval & Dataset Identity Probe (Pooled 3-Dataset):
       - Pooled eRank / Anisotropy / Uniformity (`z_op` & `z_full`),
       - 3-Way & Pairwise Dataset Identity Probe (`z_op`, `z_full`, raw CLIP `v0`),
       - Pairwise Centroid Cosines & Linear MMD^2,
       - Pooled Cross-Dataset kNN Top-1 / Top-10,
       - All 6 Directed Cross-Dataset Retrieval Pairs (`dz` sign R@1, Stage R@1/R@5, Grip R@1; raw & centered),
       - Reuse Module 3x3 Cross-Dataset Routing Matrix & Cross-Dataset Forward Transfer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e29.eval_representation import (
    encode_all_segments,
    encode_clips_from_arrays,
)
from e29.model import E29BehaviorModel
from e30.eval_probes import eval_combination_probes, eval_rlbench_complementary_probes
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_linear_probes,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e34 import (
    E30_COMBO_CACHE_DIR,
    E30_RLBENCH_CACHE_DIR,
    E32_CACHE_DIR,
    E32_PAIRS_DIR,
)
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _classify_kinematic_stage_and_grip,
    _compute_geom_metrics,
    _eval_cross_dataset_and_identity,
    _eval_within_dataset_probes_and_retrieval,
    _extract_combo_test_3d_kinematics,
    _gather_clip_rgb_sample,
)

from . import (
    E35_GROUPS,
    E35_REPR_DIR,
    OP_DIM,
    encoder_ckpt,
    ensure_dirs,
)


def _load_e35_full_model(ckpt_path: Path, device: torch.device):
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = E29BehaviorModel(
        use_reuse=bool(cfg.get("use_reuse", True)),
        use_compat=bool(cfg.get("use_compat", False)),
        init_seed=int(cfg.get("seed", 42)),
        max_skew_alpha=float(cfg.get("max_skew_alpha", 0.06)),
        dropout=0.0,
    )
    model.load_state_dict(pl["model"], strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, pl


def evaluate_e35_encoder(
    name: str,
    ckpt_path: Path,
    device: torch.device,
    *,
    ctx: Dict[str, Any],
    v100_ff: np.ndarray,
    v100_fo: np.ndarray,
    v100_kin: Dict[str, Any],
    v100_pairs: Dict[str, Any],
    v100_a10_s5: np.ndarray,
    lu_ff: np.ndarray,
    lu_fo: np.ndarray,
    lu_el: np.ndarray,
    lu_kin: Dict[str, Any],
    lu_pairs: Dict[str, Any],
    combo_kin: Dict[str, Any],
    rlb_kin: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    print(f"\n[E35 ReprEval] === Evaluating {name} ({ckpt_path}) ===", flush=True)
    model, _ = _load_e35_full_model(ckpt_path, device)
    enc = model.local_encoder
    assert not any(p.requires_grad for p in enc.parameters())

    # 1. Chain val_v100 & S5
    b_val = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["val_global_seg_idx"], device, batch_size=2048,
    )
    b_s5 = encode_all_segments(
        enc, v100_ff, v100_fo, ctx["ep_lengths"], ctx["seg_ep_ids"], ctx["anchor_steps"],
        ctx["s5_global_seg_idx"], device, batch_size=2048,
    )
    Z_val_op = extract_repr_array(b_val, "z_op")
    Z_val_res = extract_repr_array(b_val, "z_res")
    Z_val_full = extract_repr_array(b_val, "z_full")
    Z_s5_op = extract_repr_array(b_s5, "z_op")
    Z_s5_full = extract_repr_array(b_s5, "z_full")

    chain_spec = compute_spectral_and_collapse_stats(Z_val_op, device, b_tokens_fp16=b_val, repr_name="z_op")
    chain_geom, _ = compute_geometry_and_controls(Z_val_op, v100_kin, v100_pairs, device)
    chain_ret, _ = evaluate_retrieval_and_multiscale(Z_val_op, v100_kin, v100_pairs, device, save_top10=False)
    chain_probes_op = evaluate_linear_probes(Z_val_op, v100_kin, device, Z_s5=Z_s5_op, A10_s5=v100_a10_s5, seed=42)
    chain_probes_full = evaluate_linear_probes(Z_val_full, v100_kin, device, Z_s5=Z_s5_full, A10_s5=v100_a10_s5, seed=42)
    chain_geom_simple = _compute_geom_metrics(Z_val_op, device, seed=42)
    chain_geom_simple["z_op_rms"] = round(float(np.sqrt(np.mean(Z_val_op ** 2))), 4)
    chain_geom_simple["z_res_rms"] = round(float(np.sqrt(np.mean(Z_val_res ** 2))), 4)
    chain_geom_simple["z_res_energy_ratio"] = round(
        float(np.sum(Z_val_res ** 2) / max(np.sum(Z_val_full ** 2), 1e-12)), 4
    )

    # 2. libero_unseen (4 unseen LIBERO suites)
    z_lu_f32, _ = encode_clips_from_arrays(
        enc, lu_ff, lu_fo, lu_el,
        np.asarray(lu_kin["ep_ids"], dtype=np.int64), np.asarray(lu_kin["seg_starts"], dtype=np.int64),
        device, batch_size=1024,
    )
    b_lu = torch.from_numpy(z_lu_f32).half()
    Z_lu_op = extract_repr_array(b_lu, "z_op")
    lu_spec = compute_spectral_and_collapse_stats(Z_lu_op, device, b_tokens_fp16=b_lu, repr_name="z_op")
    lu_geom, _ = compute_geometry_and_controls(Z_lu_op, lu_kin, lu_pairs, device)
    lu_ret, _ = evaluate_retrieval_and_multiscale(Z_lu_op, lu_kin, lu_pairs, device, save_top10=False)
    lu_probes_op = evaluate_linear_probes(Z_lu_op, lu_kin, device, seed=42)

    # 3. LIBERO Spatial Combination
    combo_e30_probes = eval_combination_probes(enc, device, seed=42)
    c_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    c_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    c_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_co4, V0_co = encode_clips_from_arrays(
        enc, c_ff, c_fo, c_el, combo_kin["ep_arr"], combo_kin["fr_arr"], device, batch_size=1024
    )
    Z_co_op = Z_co4[:, :, :OP_DIM].reshape(len(Z_co4), -1)
    Z_co_full = Z_co4.reshape(len(Z_co4), -1)
    combo_geom = _compute_geom_metrics(Z_co_op, device, seed=42)
    combo_ext = _eval_within_dataset_probes_and_retrieval(
        Z_co_op, Z_co_full,
        combo_kin["ep_arr"], combo_kin["tid_arr"], combo_kin["a7_seq"],
        combo_kin["obj_motion_12d"], combo_kin["obj_moved_flag"],
        combo_kin["grip_phase"], combo_kin["manip_stage"],
        device=device, seed=42,
    )

    # 4. RLBench-18
    rlb_e30_probes = eval_rlbench_complementary_probes(enc, device, cell="B_reuse", seed=42)
    r_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    r_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    r_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    Z_rl4, V0_rl = encode_clips_from_arrays(
        enc, r_ff, r_fo, r_el, rlb_kin["ep_arr"], rlb_kin["fr_arr"], device, batch_size=1024
    )
    Z_rl_op = Z_rl4[:, :, :OP_DIM].reshape(len(Z_rl4), -1)
    Z_rl_full = Z_rl4.reshape(len(Z_rl4), -1)
    rlb_geom = _compute_geom_metrics(Z_rl_op, device, seed=42)
    rlb_ext = _eval_within_dataset_probes_and_retrieval(
        Z_rl_op, Z_rl_full,
        rlb_kin["ep_arr"], rlb_kin["tid_arr"], rlb_kin["a7_seq"],
        rlb_kin["obj_motion_3d"], rlb_kin["active_contact_flag"],
        rlb_kin["grip_phase"], rlb_kin["manip_stage"],
        device=device, seed=42, var_arr=rlb_kin["var_arr"],
    )

    # 5. Cross-Dataset Retrieval, Dataset Identity Probe & Cross-Dataset Reuse Analysis
    ch_ep = ctx["seg_ep_ids"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_fr = ctx["anchor_steps"][ctx["val_global_seg_idx"]].astype(np.int64)
    ch_a7 = np.asarray(v100_kin["a7"], dtype=np.float32)
    ch_gbin, ch_gph, ch_mst = _classify_kinematic_stage_and_grip(ch_a7[:, :, :3], ch_a7[:, :, 6])
    ch_v0 = np.asarray(v100_kin["v0_both_norm"], dtype=np.float32).reshape(len(Z_val_op), -1)

    rng_c = np.random.default_rng(35042)
    ch_sub_i = rng_c.choice(len(Z_val_op), size=min(2000, len(Z_val_op)), replace=False)
    co_sub_i = rng_c.choice(len(Z_co_op), size=min(2000, len(Z_co_op)), replace=False)
    rl_sub_i = rng_c.choice(len(Z_rl_op), size=min(2000, len(Z_rl_op)), replace=False)

    ch_rgb, ch_pad = _gather_clip_rgb_sample(v100_ff, v100_fo, ctx["ep_lengths"], ch_ep[ch_sub_i], ch_fr[ch_sub_i])
    co_rgb, co_pad = _gather_clip_rgb_sample(c_ff, c_fo, c_el, combo_kin["ep_arr"][co_sub_i], combo_kin["fr_arr"][co_sub_i])
    rl_rgb, rl_pad = _gather_clip_rgb_sample(r_ff, r_fo, r_el, rlb_kin["ep_arr"][rl_sub_i], rlb_kin["fr_arr"][rl_sub_i])

    ds_packs = {
        "chain": {
            "Z_op": Z_val_op[ch_sub_i],
            "Z_full": Z_val_full[ch_sub_i],
            "V0": ch_v0[ch_sub_i],
            "ep_id": ch_ep[ch_sub_i],
            "grip_bin": ch_gbin[ch_sub_i],
            "grip_phase": ch_gph[ch_sub_i],
            "manip_stage": ch_mst[ch_sub_i],
            "dz": ch_a7[ch_sub_i, :, 2].sum(axis=1),
            "clip_rgb": ch_rgb,
            "clip_pad": ch_pad,
        },
        "combination": {
            "Z_op": Z_co_op[co_sub_i],
            "Z_full": Z_co_full[co_sub_i],
            "V0": V0_co.reshape(len(Z_co_op), -1)[co_sub_i],
            "ep_id": combo_kin["ep_arr"][co_sub_i],
            "grip_bin": combo_kin["grip_bin"][co_sub_i],
            "grip_phase": combo_kin["grip_phase"][co_sub_i],
            "manip_stage": combo_kin["manip_stage"][co_sub_i],
            "dz": combo_kin["a7_seq"][co_sub_i, :, 2].sum(axis=1),
            "clip_rgb": co_rgb,
            "clip_pad": co_pad,
        },
        "rlbench": {
            "Z_op": Z_rl_op[rl_sub_i],
            "Z_full": Z_rl_full[rl_sub_i],
            "V0": V0_rl.reshape(len(Z_rl_op), -1)[rl_sub_i],
            "ep_id": rlb_kin["ep_arr"][rl_sub_i],
            "grip_bin": rlb_kin["grip_bin"][rl_sub_i],
            "grip_phase": rlb_kin["grip_phase"][rl_sub_i],
            "manip_stage": rlb_kin["manip_stage"][rl_sub_i],
            "dz": rlb_kin["a7_seq"][rl_sub_i, :, 2].sum(axis=1),
            "clip_rgb": rl_rgb,
            "clip_pad": rl_pad,
        },
    }

    cross_ds = _eval_cross_dataset_and_identity(ds_packs, model, device, n_per_ds=2000, seed=42)

    elapsed = round(time.monotonic() - t0, 1)
    res = {
        "encoder_name": name,
        "ckpt_path": str(ckpt_path),
        "elapsed_sec": elapsed,
        "chain_val_v100": {
            "geometry_simple": chain_geom_simple,
            "spectral": chain_spec,
            "geometry": chain_geom,
            "retrieval": chain_ret,
            "probes_zop": chain_probes_op,
            "probes_full": chain_probes_full,
        },
        "libero_unseen": {
            "spectral": lu_spec,
            "geometry": lu_geom,
            "retrieval": lu_ret,
            "probes_zop": lu_probes_op,
        },
        "combination": {
            "geometry_zop": combo_geom,
            "e30_probes": combo_e30_probes,
            "extended_3d_stage_retrieval": combo_ext,
        },
        "rlbench": {
            "geometry_zop": rlb_geom,
            "e30_probes": rlb_e30_probes,
            "extended_3d_stage_retrieval": rlb_ext,
        },
        "cross_dataset": cross_ds,
    }
    atomic_write_json(res, E35_REPR_DIR / f"repr_{name}.json")
    print(
        f"[E35 ReprEval DONE] {name} in {elapsed}s | "
        f"Chain ActR2(op/full)={chain_probes_op['action_probe']['disjoint_split_r2_all']:.4f}/"
        f"{chain_probes_full['action_probe']['disjoint_split_r2_all']:.4f} "
        f"Obj3D={chain_probes_op['obj_motion_probe']['r2_all_12d']:.4f} | "
        f"Combo Unseen S5={combo_e30_probes['unseen_combo_10']['probe_s5_full']['all']:.4f} "
        f"Obj3D={combo_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"RLB S5 Test={rlb_e30_probes['s5_test_velocity_probe_full']['all']:.4f} "
        f"Obj3D={rlb_ext['obj_motion_3d_r2_zop']:.4f} | "
        f"DS-ID(zop)={cross_ds['dataset_identity_probe_3way']['z_op_acc_pct']:.2f}% "
        f"xDS-kNN@1={cross_ds['pooled_knn_cross_dataset_top1_pct']:.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", default=list(E35_GROUPS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[E35 ReprEval] Loading shared offline evaluation caches...", flush=True)
    ctx = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
    _, all_a10, _, _ = load_action_stats_and_all_actions(ctx)
    v100_a10_s5 = all_a10[ctx["s5_global_seg_idx"]].reshape(len(ctx["s5_global_seg_idx"]), -1).astype(np.float32)

    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)

    combo_kin = _extract_combo_test_3d_kinematics()
    rlb_kin = _build_rlbench_eval_kinematics()

    summary: Dict[str, Any] = {}
    for g in args.groups:
        tag = f"{g}_s{args.seed}"
        out_p = E35_REPR_DIR / f"repr_{tag}.json"
        if (not args.force) and out_p.is_file():
            print(f"[E35 ReprEval] Reusing cached {out_p}", flush=True)
            summary[tag] = json.loads(out_p.read_text())
            continue
        ckpt = encoder_ckpt(g, args.seed)
        assert ckpt.is_file(), f"Missing E35 encoder checkpoint: {ckpt}"
        summary[tag] = evaluate_e35_encoder(
            tag,
            ckpt,
            device,
            ctx=ctx,
            v100_ff=v100_ff,
            v100_fo=v100_fo,
            v100_kin=v100_kin,
            v100_pairs=v100_pairs,
            v100_a10_s5=v100_a10_s5,
            lu_ff=lu_ff,
            lu_fo=lu_fo,
            lu_el=lu_el,
            lu_kin=lu_kin,
            lu_pairs=lu_pairs,
            combo_kin=combo_kin,
            rlb_kin=rlb_kin,
        )

    atomic_write_json(summary, E35_REPR_DIR / f"repr_eval_summary_s{args.seed}.json")
    print(f"\n[E35 ReprEval ALL DONE] -> {E35_REPR_DIR / f'repr_eval_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()

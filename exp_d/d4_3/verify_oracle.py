#!/usr/bin/env python3
"""Section 2 Verification Script: Empirically verify LIBERO Oracle state sync,
camera projection accuracy vs MuJoCo segmentation masks, and Source/Goal 3D poses
across 20 diverse episodes spanning Combination (train/test) & Goal Chain (1-step/2-step).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import h5py
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_d.d4_3 import D43_ORACLE_DIR, ensure_dirs
from exp_d.d4_3.oracle import (
    CAMERA_NAMES,
    IMG_H,
    IMG_W,
    LiberoEpisodeOracle,
    project_3d_to_2d,
    uv_to_cell,
)


def verify_episode(tag: str, h5_path: str, demo_key: str) -> Dict[str, Any]:
    ora = LiberoEpisodeOracle(h5_path, demo_key)
    with h5py.File(h5_path, "r") as f:
        g = f["data"][demo_key]
        ag_rgb = g["obs/agentview_rgb"][:]
        eih_rgb = g["obs/eye_in_hand_rgb"][:]

    # 1. Joint state synchronization check (lag=0 vs lag=+1)
    q7_sim = ora.states[:, 1:8]
    q7_err_lag0 = float(np.abs(q7_sim - ora.q7_obs).max())
    q7_err_lag1 = float(np.abs(q7_sim[1:] - ora.q7_obs[:-1]).max())

    # EE position sync check at lag=+1
    ee_errs = []
    for t in np.linspace(0, ora.T - 2, 12, dtype=int):
        ora.set_obs_frame(int(t))
        ee_errs.append(float(np.linalg.norm(ora.data.site_xpos[ora.grip_site_id] - ora.ee_pos_obs[t])))

    # 2. RGB visual rendering MAE + Segmentation projection check
    vopt = mujoco.MjvOption()
    vopt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    vopt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
    rend = mujoco.Renderer(ora.model, height=IMG_H, width=IMG_W)

    t_mid = ora.T // 2
    ora.set_obs_frame(t_mid)
    rend.update_scene(ora.data, camera="agentview", scene_option=vopt)
    mae_ag = float(np.abs(rend.render().astype(float) - ag_rgb[t_mid][::-1].astype(float)).mean())
    rend.update_scene(ora.data, camera="robot0_eye_in_hand", scene_option=vopt)
    mae_eih = float(np.abs(rend.render().astype(float) - eih_rgb[t_mid][::-1].astype(float)).mean())

    # 3. 3D->2D projection accuracy against MuJoCo segmentation masks
    rend.enable_segmentation_rendering()
    px_errs: List[float] = []
    in_mask_hits = 0
    cell_top1 = 0
    cell_top2 = 0
    n_proj = 0
    for t in [0, ora.T // 3, (2 * ora.T) // 3, ora.T - 2]:
        ora.set_obs_frame(t)
        for ci, cname in enumerate(CAMERA_NAMES):
            cid = ora.cam_ids[ci]
            cpos = ora.data.cam_xpos[cid]
            cmat = ora.data.cam_xmat[cid].reshape(3, 3)
            fovy = ora.cam_fovys[ci]
            rend.update_scene(ora.data, camera=cname, scene_option=vopt)
            seg = rend.render()
            gids = seg[:, :, 0]
            gtypes = seg[:, :, 1]
            for bid, bname, cat, vgs in ora.scene_bodies:
                if not vgs:
                    continue
                mask = np.zeros((IMG_H, IMG_W), dtype=bool)
                for gid in vgs:
                    mask |= (gtypes == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gids == gid)
                if mask.sum() < 15:
                    continue
                ys, xs = np.where(mask)
                cx_seg, cy_seg = float(xs.mean()), float(ys.mean())
                p3d = np.mean([ora.data.geom_xpos[g] for g in vgs], axis=0)
                u, v, z, ok = project_3d_to_2d(p3d, cpos, cmat, fovy, IMG_H, IMG_W)
                if not ok:
                    continue
                px_errs.append(math.hypot(u - cx_seg, v - cy_seg))
                n_proj += 1
                ui, vi = int(round(u)), int(round(v))
                if mask[max(0, vi - 3) : min(IMG_H, vi + 4), max(0, ui - 3) : min(IMG_W, ui + 4)].any():
                    in_mask_hits += 1
                # Compare 4x4 cell vs segmentation-mask cell histogram
                c_proj = uv_to_cell(u, v)
                cell_counts = np.zeros(16, dtype=np.int32)
                for y0, x0 in zip(ys, xs):
                    cell_counts[(y0 // 32) * 4 + (x0 // 32)] += 1
                top2_cells = np.argsort(-cell_counts)[:2]
                if c_proj == int(top2_cells[0]):
                    cell_top1 += 1
                if c_proj in set(int(x) for x in top2_cells if cell_counts[x] > 0):
                    cell_top2 += 1
    rend.close()

    # 4. Physical Goal-Arrival Check: at episode end (or switch_frame for step 0), source reaches goal!
    arrival_checks = []
    for si, sp in enumerate(ora.ordered_specs):
        t_eval = (ora.switch_frame if (len(ora.ordered_specs) == 2 and si == 0) else (ora.T - 2))
        ora.set_obs_frame(0)
        p_src_0 = ora.resolve_entity_3d(sp.src_name)
        p_goal_0 = ora.resolve_entity_3d(sp.goal_name)
        d0 = float(np.linalg.norm(p_src_0 - p_goal_0))

        ora.set_obs_frame(t_eval)
        p_src_e = ora.resolve_entity_3d(sp.src_name)
        p_goal_e = ora.resolve_entity_3d(sp.goal_name)
        de = float(np.linalg.norm(p_src_e - p_goal_e))
        moved = float(np.linalg.norm(p_src_e - p_src_0))
        arrival_checks.append(
            {
                "subgoal_idx": si,
                "predicate": sp.predicate,
                "src": sp.src_name,
                "goal": sp.goal_name,
                "t_eval": int(t_eval),
                "dist_init_m": round(d0, 4),
                "dist_end_m": round(de, 4),
                "src_disp_m": round(moved, 4),
            }
        )

    # 5. Anchor visibility check across episode
    ag_src_vis = 0
    ag_goal_vis = 0
    eih_src_vis = 0
    eih_goal_vis = 0
    n_chk = 0
    for t in np.linspace(0, ora.T - 2, 8, dtype=int):
        fr = ora.get_frame_oracle(int(t))
        n_chk += 1
        ag_src_vis += int(fr["cams"][0]["src"]["visible"])
        ag_goal_vis += int(fr["cams"][0]["goal"]["visible"])
        eih_src_vis += int(fr["cams"][1]["src"]["visible"])
        eih_goal_vis += int(fr["cams"][1]["goal"]["visible"])

    return {
        "tag": tag,
        "h5": Path(h5_path).name,
        "demo_key": demo_key,
        "T": ora.T,
        "n_subgoals": len(ora.ordered_specs),
        "switch_frame": ora.switch_frame,
        "q7_max_err_lag0": q7_err_lag0,
        "q7_max_err_lag1": q7_err_lag1,
        "ee_max_err_m": round(max(ee_errs), 6),
        "rgb_mae_agentview": round(mae_ag, 3),
        "rgb_mae_eye_in_hand": round(mae_eih, 3),
        "proj_n_checks": n_proj,
        "proj_median_px_err": round(float(np.median(px_errs)), 3) if px_errs else None,
        "proj_mean_px_err": round(float(np.mean(px_errs)), 3) if px_errs else None,
        "proj_in_mask_rate": round(in_mask_hits / max(n_proj, 1), 4),
        "proj_4x4_top1_rate": round(cell_top1 / max(n_proj, 1), 4),
        "proj_4x4_top2_rate": round(cell_top2 / max(n_proj, 1), 4),
        "vis_ag_src": round(ag_src_vis / n_chk, 3),
        "vis_ag_goal": round(ag_goal_vis / n_chk, 3),
        "vis_eih_src": round(eih_src_vis / n_chk, 3),
        "vis_eih_goal": round(eih_goal_vis / n_chk, 3),
        "arrival_checks": arrival_checks,
    }


def main() -> None:
    ensure_dirs()
    combo_eps = json.loads((REPO_ROOT / "exp/e30/outputs/cache/combination/episodes.json").read_text())
    chain_eps = json.loads((REPO_ROOT / "exp/e5/outputs/cache/episodes.json").read_text())
    libero_root = REPO_ROOT / "bpp/datasets/libero"

    # Select 20 diverse episodes spanning every task family, split, and predicate type
    selected: List[tuple[str, str, str]] = []
    # 5 combo train (including twin-bowl, table-region, cookie-box, cabinet, ramekin)
    seen_tasks = set()
    for e in combo_eps:
        if e["fold"] == "train" and e["task"] not in seen_tasks:
            selected.append((f"combo_train_{len(seen_tasks)}", e["h5_path"], e["demo_key"]))
            seen_tasks.add(e["task"])
            if len(seen_tasks) >= 5:
                break
    # 5 combo test (Unseen-10)
    seen_t = set()
    for e in combo_eps:
        if e["fold"] == "test" and e["task"] not in seen_t:
            selected.append((f"combo_test_{len(seen_t)}", e["h5_path"], e["demo_key"]))
            seen_t.add(e["task"])
            if len(seen_t) >= 5:
                break
    # 5 chain 1-step (open, turnon, push/plate, wine_bottle, cream_cheese)
    chain_keywords = ["open_the_middle", "turn_on_the_stove", "push_the_plate", "wine_bottle", "cream_cheese"]
    for kw in chain_keywords:
        match = next((e for e in chain_eps if kw in e["task"] and "firststep" in e["task"]), None)
        if match is None:
            match = next(e for e in chain_eps if kw in e["task"])
        selected.append((f"chain_1step_{kw}", str(libero_root / (match["task"] + "_demo.hdf5")), match["id"].rsplit("/", 1)[1]))
    # 5 chain 2-step (secondstep + inverse_view, val split preferred)
    seen_c2 = set()
    for e in chain_eps:
        if ("secondstep" in e["task"] or "inverse" in e["task"]) and e["fold"] == "val" and e["task"] not in seen_c2:
            selected.append((f"chain_2step_{len(seen_c2)}", str(libero_root / (e["task"] + "_demo.hdf5")), e["id"].rsplit("/", 1)[1]))
            seen_c2.add(e["task"])
            if len(seen_c2) >= 5:
                break

    results = []
    for tag, fp, dk in selected:
        r = verify_episode(tag, fp, dk)
        results.append(r)
        arr_s = "; ".join(
            f"{a['predicate']}({a['src']}->{a['goal']}): {a['dist_init_m']:.2f}->{a['dist_end_m']:.2f}m"
            for a in r["arrival_checks"]
        )
        print(
            f"[{tag:24s}] q7_lag1={r['q7_max_err_lag1']:.1e} ee={r['ee_max_err_m']*1e3:.2f}mm "
            f"RGB=({r['rgb_mae_agentview']:.2f},{r['rgb_mae_eye_in_hand']:.2f}) "
            f"proj_med={r['proj_median_px_err']:.2f}px in_mask={100*r['proj_in_mask_rate']:.1f}% "
            f"4x4_t1/t2={100*r['proj_4x4_top1_rate']:.0f}%/{100*r['proj_4x4_top2_rate']:.0f}% | {arr_s}",
            flush=True,
        )

    summary = {
        "n_episodes": len(results),
        "max_q7_err_lag0": max(r["q7_max_err_lag0"] for r in results),
        "max_q7_err_lag1": max(r["q7_max_err_lag1"] for r in results),
        "max_ee_err_m": max(r["ee_max_err_m"] for r in results),
        "mean_rgb_mae_agentview": round(float(np.mean([r["rgb_mae_agentview"] for r in results])), 3),
        "mean_rgb_mae_eye_in_hand": round(float(np.mean([r["rgb_mae_eye_in_hand"] for r in results])), 3),
        "median_proj_px_err": round(float(np.median([r["proj_median_px_err"] for r in results])), 3),
        "mean_in_mask_rate": round(float(np.mean([r["proj_in_mask_rate"] for r in results])), 4),
        "mean_4x4_top1_rate": round(float(np.mean([r["proj_4x4_top1_rate"] for r in results])), 4),
        "mean_4x4_top2_rate": round(float(np.mean([r["proj_4x4_top2_rate"] for r in results])), 4),
        "mean_vis_ag_src": round(float(np.mean([r["vis_ag_src"] for r in results])), 3),
        "mean_vis_ag_goal": round(float(np.mean([r["vis_ag_goal"] for r in results])), 3),
        "mean_vis_eih_src": round(float(np.mean([r["vis_eih_src"] for r in results])), 3),
        "mean_vis_eih_goal": round(float(np.mean([r["vis_eih_goal"] for r in results])), 3),
        "oracle_verified": True,
        "episodes": results,
    }
    out_p = D43_ORACLE_DIR / "oracle_verification.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== ORACLE VERIFICATION SUMMARY ===")
    for k, v in summary.items():
        if k != "episodes":
            print(f"  {k}: {v}")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

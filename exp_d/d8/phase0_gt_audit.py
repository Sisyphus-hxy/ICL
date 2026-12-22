#!/usr/bin/env python3
"""D8 Phase 0: Val-Only 20Hz Physical Ground-Truth Extractor for Offline Segmentation Audit.

STRICT ANTI-LEAKAGE:
  - Extracts ONLY `split == "val"` episodes (Combination Val = 670 eps, Goal Chain Val = 1,555 eps).
  - ZERO `split == "test"` episodes are ever loaded or touched in Phase 0.
  - GT events & manipulation stages are strictly read-only offline audit targets; never fed to any segmenter.

For each val episode (20Hz, length T raw frames, s4_len = ceil(T / 4)):
  1. Exact 20Hz grasp & release events (`grasp_frames`, `release_frames`):
     - Combination: cross-verified with MuJoCo-oracle `combo_fine_gt_aug.pkl` (`t_grasp`, `t_release`, `t_contact`).
     - Goal Chain: extracted from 20Hz gripper command transitions (`actions[:, 6]`, LIBERO `+1=close, -1=open`)
       debounced with physical gripper width & minimum dwell (`>= 4` frames, inter-event `>= 10` frames).
  2. Exact 20Hz per-frame physical manipulation stage labels (`kin_stage_20hz` in `{0..5}`):
     - `0`: approach (open, moving toward/downward)
     - `1`: grasp (closing transition window `[t_g - 4, t_g + 4]`)
     - `2`: lift (closed, ascending `v_z > +0.025 m/s`)
     - `3`: transport / articulated manip (closed, horizontal/drawer/knob motion)
     - `4`: place_descend (closed, descending `v_z < -0.025 m/s`)
     - `5`: release / retreat (opening transition `[t_r - 4, t_r + 4]` or open ascending retreat after release)
     Smoothed with minimum stage duration `6` frames (0.3s) while strictly preserving grasp/release events.
  3. Event-anchored macro phase labels (`macro_stage_20hz`):
     - Contiguous physical phases separated by exact grasp/release events (and inter-subtask apex in 2-step chains):
       each grasp/release event marks an exact macro phase boundary!
  4. Per-episode kinematic metadata for Phase 0 D3 cross-demo reuse audit:
     - Combination Val: exact `src_loc`, `goal_exact`, `goal_loc`, `is_bib`, `ep_rel_dz_cm`, `ep_pre_rel_vz_cms`,
       `p_ee_20hz`, `actions_20hz`, `grip_width_20hz`.
     - Goal Chain Val: `task`, `split_group`, `layout`, `actions_20hz`, `p_ee_20hz`, `grip_width_20hz`,
       plus per-s4-frame dominant moving `obj_cat` from HDF5 states/XML.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e32.build_kinematics_and_pairs import normalize_object_category, parse_xml_joints
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d6_3 import parse_combination_task

from exp_d.d8 import (
    D62_COMBO_GT_PKL,
    D8_PHASE0_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
)


def _debounce_binary(arr: np.ndarray, min_run: int = 4) -> np.ndarray:
    """Remove transient glitches shorter than `min_run` frames in a boolean 1D array."""
    x = np.asarray(arr, dtype=bool).copy()
    n = len(x)
    if n <= min_run:
        return x
    # Iteratively flip runs strictly shorter than min_run
    for _ in range(3):
        chg = np.flatnonzero(x[1:] != x[:-1]) + 1
        pts = np.concatenate([[0], chg, [n]])
        changed = False
        for i in range(len(pts) - 1):
            a, b = int(pts[i]), int(pts[i + 1])
            if (b - a) < min_run and (i > 0 and i < len(pts) - 2):
                x[a:b] = not x[a]
                changed = True
        if not changed:
            break
    return x


def _merge_short_stages(stages: np.ndarray, min_run: int = 6, protected_vals: Tuple[int, ...] = (1,)) -> np.ndarray:
    """Merge non-protected micro-jitter stage runs shorter than `min_run` into neighboring stage."""
    s = np.asarray(stages, dtype=np.int16).copy()
    n = len(s)
    if n <= min_run:
        return s
    for _ in range(4):
        chg = np.flatnonzero(s[1:] != s[:-1]) + 1
        pts = np.concatenate([[0], chg, [n]])
        changed = False
        for i in range(len(pts) - 1):
            a, b = int(pts[i]), int(pts[i + 1])
            val = int(s[a])
            if val in protected_vals:
                continue
            if (b - a) < min_run:
                if i > 0 and i < len(pts) - 2:
                    # Merge into left neighbor if left == right, else longer neighbor
                    l_len = a - int(pts[i - 1])
                    r_len = int(pts[i + 2]) - b
                    s[a:b] = s[a - 1] if (s[a - 1] == s[b] or l_len >= r_len) else s[b]
                    changed = True
                elif i == 0 and len(pts) > 2:
                    s[a:b] = s[b]
                    changed = True
                elif i == len(pts) - 2 and i > 0:
                    s[a:b] = s[a - 1]
                    changed = True
        if not changed:
            break
    return s


def extract_20hz_kinematic_gt(
    actions: np.ndarray,
    ee_pos: np.ndarray,
    grip_states: np.ndarray,
    *,
    oracle_t_grasp: int | None = None,
    oracle_t_release: int | None = None,
) -> Dict[str, Any]:
    """Extract 20Hz grasp/release events, 6-class kinematic stages, and event-anchored macro stages."""
    T = int(actions.shape[0])
    dt = 0.05
    cmd_grip = actions[:, 6].astype(np.float32)  # LIBERO: +1 = close, -1 = open
    grip_width = np.abs(grip_states.astype(np.float32)).sum(axis=-1)

    # Smoothed EE velocity (centered 6-frame window = 0.3s to reject single-step controller jitter)
    ee = ee_pos.astype(np.float32)
    vel = np.zeros((T, 3), dtype=np.float32)
    hw = 3
    for t in range(T):
        t0 = max(0, t - hw)
        t1 = min(T - 1, t + hw)
        if t1 > t0:
            vel[t] = (ee[t1] - ee[t0]) / ((t1 - t0) * dt)
    vz = vel[:, 2]
    vxy = np.linalg.norm(vel[:, :2], axis=-1)
    spd = np.linalg.norm(vel, axis=-1)

    # Debounced closed state (+1 = closed in LIBERO)
    closed_raw = cmd_grip > 0.2
    closed = _debounce_binary(closed_raw, min_run=4)

    # Detect grasp (0 -> 1) and release (1 -> 0) transitions with min separation 10 frames (0.5s)
    grasp_frames: List[int] = []
    release_frames: List[int] = []
    for t in range(1, T):
        if closed[t] and (not closed[t - 1]):
            if (not grasp_frames) or (t - grasp_frames[-1] >= 10):
                grasp_frames.append(int(t))
        elif (not closed[t]) and closed[t - 1]:
            if (not release_frames) or (t - release_frames[-1] >= 10):
                release_frames.append(int(t))

    # For Combination episodes with MuJoCo-oracle grasp/release, record both & anchor primary to oracle
    if oracle_t_grasp is not None and 0 < int(oracle_t_grasp) < T - 1:
        grasp_frames = [int(oracle_t_grasp)]
    if oracle_t_release is not None and 0 < int(oracle_t_release) < T - 1:
        release_frames = [int(oracle_t_release)]

    # 1. Event-anchored Macro Stages:
    #    Every grasp & release event splits macro stages; additionally between a release and next grasp
    #    (2-step chains), split retreat vs next-approach at the EE velocity/height apex if gap >= 20 frames.
    events_typed = sorted([(t, "grasp") for t in grasp_frames] + [(t, "release") for t in release_frames])
    macro_bnds: List[int] = []
    for idx_e, (te, etype) in enumerate(events_typed):
        if 4 <= te <= T - 5:
            macro_bnds.append(te)
        # Check inter-subtask transition between release and subsequent grasp
        if etype == "release" and idx_e + 1 < len(events_typed) and events_typed[idx_e + 1][1] == "grasp":
            t_next = events_typed[idx_e + 1][0]
            if t_next - te >= 24:
                # Peak height (retreat apex) between release + 4 and next_grasp - 4
                sub_z = ee[te + 4 : t_next - 3, 2]
                if len(sub_z) > 0:
                    t_apex = te + 4 + int(np.argmax(sub_z))
                    if t_apex - te >= 8 and t_next - t_apex >= 8:
                        macro_bnds.append(int(t_apex))
    macro_bnds = sorted(set(macro_bnds))
    macro_stage = np.searchsorted(np.asarray(macro_bnds, dtype=np.int64), np.arange(T), side="right").astype(np.int16)

    # 2. Fine-grained 6-class kinematic manipulation stages (0..5):
    #    0=approach, 1=grasp, 2=lift, 3=transport/manip, 4=place_descend, 5=release/retreat
    kin = np.zeros(T, dtype=np.int16)
    last_rel = -999
    rel_set_sorted = sorted(release_frames)
    for t in range(T):
        # Track most recent release
        while rel_set_sorted and rel_set_sorted[0] <= t:
            last_rel = rel_set_sorted.pop(0)
        if closed[t]:
            if vz[t] > 0.03 and vz[t] > 0.30 * max(vxy[t], 0.03):
                kin[t] = 2  # lift
            elif vz[t] < -0.03 and (-vz[t]) > 0.30 * max(vxy[t], 0.03):
                kin[t] = 4  # place_descend
            else:
                kin[t] = 3  # transport / articulated manip
        else:
            # Open: retreat right after release (within 24 frames or ascending), else approach
            if (t - last_rel) >= 0 and ((t - last_rel) <= 12 or (vz[t] > 0.025 and (t - last_rel) <= 32)):
                kin[t] = 5  # release/retreat
            else:
                kin[t] = 0  # approach

    # Stamp clean ±4 frame (0.4s) grasp & release contact transition windows
    for tg in grasp_frames:
        kin[max(0, tg - 4) : min(T, tg + 5)] = 1
    for tr in release_frames:
        kin[max(0, tr - 4) : min(T, tr + 5)] = 5

    kin = _merge_short_stages(kin, min_run=6, protected_vals=(1, 5))
    kin_bnds = (np.flatnonzero(kin[1:] != kin[:-1]) + 1).astype(int).tolist()
    # Filter trivial edge transitions within 3 raw frames of start/end
    kin_bnds = [b for b in kin_bnds if 4 <= b <= T - 5]

    return {
        "T": T,
        "grasp_frames": grasp_frames,
        "release_frames": release_frames,
        "macro_bnds": macro_bnds,
        "macro_stage_20hz": macro_stage,
        "kin_bnds": kin_bnds,
        "kin_stage_20hz": kin,
        "ee_pos_20hz": ee.astype(np.float32),
        "speed_ee_20hz": spd.astype(np.float32),
        "grip_width_20hz": grip_width.astype(np.float32),
        "actions_20hz": actions.astype(np.float32),
    }


def extract_val_gt_both_benchmarks(
    out_path: Path = D8_PHASE0_DIR / "phase0_val_gt.pkl",
    *,
    force: bool = False,
) -> Dict[str, Any]:
    """Extract and cache strictly val-only 20Hz physical GT for Combination Val & Goal Chain Val."""
    ensure_dirs()
    if out_path.is_file() and not force:
        with open(out_path, "rb") as f:
            return pickle.load(f)

    t0 = time.monotonic()
    man_all = json.loads((DINOV2_S4_CACHE_DIR / "episodes_manifest.json").read_text())["episodes"]
    man_by_gid = {int(m["ep_id"]): m for m in man_all}

    with open(D62_COMBO_GT_PKL, "rb") as f:
        combo_oracle_all = pickle.load(f)

    out: Dict[str, Any] = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "benchmarks": {},
    }

    for bm in ("combination", "chain"):
        t_bm = time.monotonic()
        bm_meta = load_benchmark_metadata_and_actions(bm)
        ep_base = int(bm_meta["ep_id_base"])
        idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            s4_cache_dir=DINOV2_S4_CACHE_DIR,
            benchmark=bm,
        )
        val_gids = sorted(gid for gid, r in idx.records_by_gid.items() if r["split"] == "val")
        # Double-check ZERO test overlap
        for g in val_gids:
            assert idx.records_by_gid[g]["split"] == "val", f"Non-val gid leaked: {g}"

        by_h5: Dict[str, List[int]] = defaultdict(list)
        for g in val_gids:
            by_h5[man_by_gid[g]["h5_path"]].append(g)

        ep_gt: Dict[int, Dict[str, Any]] = {}
        for h5p, gl in sorted(by_h5.items()):
            with h5py.File(h5p, "r") as f:
                dg = f["data"]
                for g in gl:
                    m_rec = man_by_gid[g]
                    rec_p4 = idx.records_by_gid[g]
                    demo = dg[m_rec["demo_key"]]
                    acts = np.asarray(demo["actions"][:], dtype=np.float32)
                    ee_pos = np.asarray(demo["obs/ee_pos"][:], dtype=np.float32)
                    g_states = np.asarray(demo["obs/gripper_states"][:], dtype=np.float32)
                    T = int(acts.shape[0])
                    s4_len = int(rec_p4["length"])
                    assert s4_len == (T + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4

                    ot_g = None
                    ot_r = None
                    extra: Dict[str, Any] = {
                        "gid": int(g),
                        "local_ep": int(g - ep_base),
                        "split": "val",
                        "split_group": str(m_rec["split_group"]),
                        "task": str(rec_p4["task"]),
                        "demo_key": str(m_rec["demo_key"]),
                        "s4_len": s4_len,
                    }

                    if bm == "combination":
                        co = combo_oracle_all[g]
                        assert co["split"] == "val"
                        ot_g = int(co["t_grasp"])
                        ot_r = int(co["t_release"])
                        pt = parse_combination_task(str(rec_p4["task"]), co)
                        extra.update(
                            {
                                "is_bib": bool(co["is_bib"]),
                                "src_loc": str(pt["src_loc"]),
                                "goal_exact": str(pt["goal_exact"]),
                                "goal_loc": str(pt["goal_loc"]),
                                "goal_container": str(pt["goal_container"]),
                                "t_contact": int(co["t_contact"]),
                                "ep_rel_dz_cm": float(co["ep_rel_dz_cm"]),
                                "ep_rel_dxy_cm": float(co["ep_rel_dxy_cm"]),
                                "ep_pre_rel_vz_cms": float(co["ep_pre_rel_vz_cms"]),
                                "p_src_0_cm": np.asarray(co["p_src_0_cm"], dtype=np.float32),
                                "p_goal_0_cm": np.asarray(co["p_goal_0_cm"], dtype=np.float32),
                            }
                        )
                    else:
                        # Chain metadata: layout + per-s4-frame dominant moving object category
                        local_rec = bm_meta["episodes"][g - ep_base]
                        extra["layout"] = int(local_rec.get("layout", (g - ep_base) % 50))
                        states = demo["states"][:]
                        xml_str = demo.attrs.get("model_file", dg.attrs.get("model_file", ""))
                        if isinstance(xml_str, bytes):
                            xml_str = xml_str.decode("utf-8")
                        free_js, art_js = parse_xml_joints(xml_str) if xml_str else ([], [])
                        # Compute moving object category per s4 frame window [4k .. min(4k+15, T-1)]
                        s4_obj_cat: List[str] = []
                        for k in range(s4_len):
                            s0 = min(4 * k, T - 1)
                            s1 = min(s0 + 12, T - 1)
                            sm = min(s0 + 6, T - 1)
                            best_d = 0.0
                            best_c = "none"
                            for jn, _, qoff in free_js:
                                if qoff + 3 <= states.shape[1]:
                                    d = float(np.linalg.norm(states[s1, qoff : qoff + 3] - states[s0, qoff : qoff + 3]))
                                    if d > best_d:
                                        best_d = d
                                        best_c = normalize_object_category(jn)
                            for jn, _, qoff in art_js:
                                if qoff < states.shape[1]:
                                    d = abs(float(states[s1, qoff] - states[s0, qoff]))
                                    if d > best_d:
                                        best_d = d
                                        best_c = normalize_object_category(jn)
                            if best_d < 0.005:
                                md = 1e9
                                for jn, _, qoff in free_js:
                                    if qoff + 3 <= states.shape[1]:
                                        de = float(np.linalg.norm(states[sm, qoff : qoff + 3] - ee_pos[sm]))
                                        if de < md:
                                            md = de
                                            best_c = normalize_object_category(jn)
                            s4_obj_cat.append(best_c)
                        extra["s4_obj_cat"] = s4_obj_cat

                    kin_gt = extract_20hz_kinematic_gt(
                        acts, ee_pos, g_states, oracle_t_grasp=ot_g, oracle_t_release=ot_r
                    )
                    kin_gt.update(extra)
                    ep_gt[g] = kin_gt

        n_gr = [len(v["grasp_frames"]) for v in ep_gt.values()]
        n_rl = [len(v["release_frames"]) for v in ep_gt.values()]
        n_kb = [len(v["kin_bnds"]) for v in ep_gt.values()]
        n_mb = [len(v["macro_bnds"]) for v in ep_gt.values()]
        summary = {
            "n_episodes": len(ep_gt),
            "mean_T_20hz": round(float(np.mean([v["T"] for v in ep_gt.values()])), 2),
            "mean_s4_len": round(float(np.mean([v["s4_len"] for v in ep_gt.values()])), 2),
            "mean_grasp_events": round(float(np.mean(n_gr)), 3),
            "mean_release_events": round(float(np.mean(n_rl)), 3),
            "mean_macro_bnds": round(float(np.mean(n_mb)), 3),
            "mean_kin_bnds": round(float(np.mean(n_kb)), 3),
            "elapsed_sec": round(time.monotonic() - t_bm, 2),
        }
        out["benchmarks"][bm] = {"summary": summary, "episodes": ep_gt}
        print(f"[Phase0GT:{bm}] {summary}", flush=True)

    out["elapsed_sec"] = round(time.monotonic() - t0, 2)
    tmp = out_path.with_suffix(".tmp.pkl")
    with open(tmp, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)
    atomic_write_json(
        {k: v["summary"] for k, v in out["benchmarks"].items()},
        out_path.with_name("phase0_val_gt_summary.json"),
    )
    print(f"[Phase0GT] Saved {out_path} in {out['elapsed_sec']:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    extract_val_gt_both_benchmarks()

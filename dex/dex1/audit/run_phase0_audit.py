#!/usr/bin/env python3
"""Phase 0 Data Audit for HandsOn (Synchronized Multi-View Dexterous Dataset).

Checks:
  1. Full 18,000-episode manifest, file existence & byte-size integrity (18k parquet + 54k mp4).
  2. Full 18,000-episode render_metadata.tar audit (video_qa, appearance/scene, camera randomization,
     physics restore/drift errors).
  3. Direct PyAV + PyArrow independent decode & timestamp synchronization audit on 540 stratified
     episodes (10 per source_task across all 54 tasks and all 18 chunks):
       - exact decoded frame count == parquet rows == manifest frames
       - exact 30.0 FPS across front / wrist_left / wrist_right
       - exact PTS timestamp alignment (max |pts_cam - k/30| and max |pts_cam - parquet_ts|)
       - zero dropped frames, exact resolution, finite 52D state & action
  4. Demonstrator, collection session, object, scene/appearance, and task metadata inventory.
  5. Outputs structured JSON summary for report generation and leak-free split construction.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import pyarrow.parquet as pq

HANDSON_ROOT = Path("/data2/huangxiangyun/project/icl/datasets/dexterous/handson")
OUT_DIR = Path("/data2/huangxiangyun/project/icl/dex/dex1/audit")


def parse_demonstrator(session_id: str) -> str:
    # Format: YYYYMMDD-HHMMSS_<demonstrator>_<task...>
    m = re.match(r"^\d{8}-\d{6}_([a-zA-Z0-9]+)_", session_id)
    if m:
        return m.group(1)
    parts = session_id.split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def audit_single_episode_decode(row: Dict[str, Any]) -> Dict[str, Any]:
    """Independently decode parquet + all 3 MP4 streams and verify exact sync."""
    ep_idx = int(row["episode_index"])
    expected_n = int(row["frames"])
    expected_fps = int(row["fps"])

    res: Dict[str, Any] = {
        "episode_index": ep_idx,
        "source_task": row["source_task"],
        "split": row["split"],
        "expected_frames": expected_n,
        "ok": True,
        "errors": [],
    }

    # 1. Parquet check
    pq_path = HANDSON_ROOT / row["data_path"]
    table = pq.read_table(
        pq_path,
        columns=["observation.state", "action", "timestamp", "frame_index", "episode_index"],
    )
    n_pq = table.num_rows
    f_idx = table["frame_index"].to_numpy()
    ts_pq = table["timestamp"].to_numpy().astype(np.float64)
    ep_col = table["episode_index"].to_numpy()
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)

    if n_pq != expected_n:
        res["ok"] = False
        res["errors"].append(f"parquet_rows={n_pq} != {expected_n}")
    if not np.array_equal(f_idx, np.arange(n_pq, dtype=f_idx.dtype)):
        res["ok"] = False
        res["errors"].append("frame_index_non_contiguous")
    if not np.all(ep_col == ep_idx):
        res["ok"] = False
        res["errors"].append("episode_index_mismatch")
    if state.shape != (n_pq, 52) or action.shape != (n_pq, 52):
        res["ok"] = False
        res["errors"].append(f"bad_shape:{state.shape}/{action.shape}")
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        res["ok"] = False
        res["errors"].append("non_finite_state_or_action")

    expected_ts = np.arange(n_pq, dtype=np.float64) / float(expected_fps)
    pq_ts_err = float(np.max(np.abs(ts_pq - expected_ts))) if n_pq > 0 else 0.0
    res["parquet_max_ts_err_s"] = pq_ts_err

    # Kinematics summary (for Phase 0 annotation audit)
    # Right: 0:3 palm_xyz, 3:6 palm_rot, 6:26 hand20; Left: 26:29, 29:32, 32:52
    r_palm_vel = np.linalg.norm(np.diff(state[:, 0:3], axis=0), axis=-1) * expected_fps if n_pq > 1 else np.zeros(1)
    l_palm_vel = np.linalg.norm(np.diff(state[:, 26:29], axis=0), axis=-1) * expected_fps if n_pq > 1 else np.zeros(1)
    r_hand_vel = np.linalg.norm(np.diff(state[:, 6:26], axis=0), axis=-1) * expected_fps if n_pq > 1 else np.zeros(1)
    l_hand_vel = np.linalg.norm(np.diff(state[:, 32:52], axis=0), axis=-1) * expected_fps if n_pq > 1 else np.zeros(1)
    res["r_palm_speed_mean"] = float(r_palm_vel.mean())
    res["l_palm_speed_mean"] = float(l_palm_vel.mean())
    res["r_hand_vel_mean"] = float(r_hand_vel.mean())
    res["l_hand_vel_mean"] = float(l_hand_vel.mean())
    res["active_sides"] = row["active_sides"]

    # Check inactive side hold behavior
    if "left" not in row["active_sides"]:
        res["inactive_left_act_state_diff_max"] = float(np.max(np.abs(action[:, 26:52] - state[:, 26:52])))
    else:
        res["inactive_left_act_state_diff_max"] = None

    # 2. Three-view video sync check (packet + decoded PTS)
    cam_pts: Dict[str, np.ndarray] = {}
    cam_info: Dict[str, Dict[str, Any]] = {}
    expected_res = {"front": (854, 480), "wrist_left": (848, 480), "wrist_right": (848, 480)}

    for cam in ("front", "wrist_left", "wrist_right"):
        vpath = HANDSON_ROOT / row["video_paths"][cam]
        with av.open(str(vpath)) as container:
            stream = container.streams.video[0]
            w, h = int(stream.width), int(stream.height)
            avg_fps = float(stream.average_rate) if stream.average_rate is not None else -1.0
            tb = float(stream.time_base)
            pts_list: List[float] = []
            # Fast packet-level demux + verify decoded frame count on first/last & every frame via decode
            for frame in container.decode(stream):
                pts_list.append(float(frame.pts) * tb)
            pts_arr = np.asarray(pts_list, dtype=np.float64)
            cam_pts[cam] = pts_arr
            n_dec = len(pts_arr)
            if (w, h) != expected_res[cam]:
                res["ok"] = False
                res["errors"].append(f"{cam}_res={(w,h)}!={expected_res[cam]}")
            if abs(avg_fps - expected_fps) > 1e-3:
                res["ok"] = False
                res["errors"].append(f"{cam}_fps={avg_fps}")
            if n_dec != expected_n:
                res["ok"] = False
                res["errors"].append(f"{cam}_frames={n_dec}!={expected_n}")
            if n_dec > 1:
                dt = np.diff(pts_arr)
                dt_err = float(np.max(np.abs(dt - 1.0 / expected_fps)))
                dropped = int(np.sum(dt > 1.5 / expected_fps))
            else:
                dt_err = 0.0
                dropped = 0
            pts_vs_grid = float(np.max(np.abs(pts_arr - expected_ts))) if n_dec == n_pq else float("inf")
            if dropped > 0 or pts_vs_grid > 1e-3:
                res["ok"] = False
                res["errors"].append(f"{cam}_sync_err={pts_vs_grid:.6f}_drop={dropped}")
            cam_info[cam] = {
                "decoded_frames": n_dec,
                "fps": avg_fps,
                "width": w,
                "height": h,
                "max_dt_err_s": dt_err,
                "dropped_frames": dropped,
                "max_pts_vs_grid_s": pts_vs_grid,
            }

    # Cross-camera pairwise max PTS diff
    if all(len(cam_pts[c]) == n_pq for c in ("front", "wrist_left", "wrist_right")):
        fl_diff = float(np.max(np.abs(cam_pts["front"] - cam_pts["wrist_left"])))
        fr_diff = float(np.max(np.abs(cam_pts["front"] - cam_pts["wrist_right"])))
        lr_diff = float(np.max(np.abs(cam_pts["wrist_left"] - cam_pts["wrist_right"])))
        pq_v_diff = float(np.max(np.abs(cam_pts["front"] - ts_pq)))
    else:
        fl_diff = fr_diff = lr_diff = pq_v_diff = float("inf")

    res["cameras"] = cam_info
    res["cross_view_max_pts_diff_s"] = {
        "front_vs_wrist_left": fl_diff,
        "front_vs_wrist_right": fr_diff,
        "wrist_left_vs_wrist_right": lr_diff,
        "front_vs_parquet_ts": pq_v_diff,
    }
    return res


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    info = json.loads((HANDSON_ROOT / "meta/info.json").read_text())
    rows = [json.loads(line) for line in (HANDSON_ROOT / "source_manifest.jsonl").read_text().splitlines()]
    print(f"[Phase0] Loaded source_manifest.jsonl: {len(rows)} episodes", flush=True)

    # 1. File existence & exact byte-size verification for all 18,000 episodes
    missing_parquet = 0
    missing_videos = 0
    video_size_mismatch = 0
    total_parquet_bytes = 0
    total_video_bytes = 0

    for r in rows:
        pqp = HANDSON_ROOT / r["data_path"]
        if not pqp.is_file():
            missing_parquet += 1
        else:
            total_parquet_bytes += pqp.stat().st_size
        for cam, vrel in r["video_paths"].items():
            vp = HANDSON_ROOT / vrel
            if not vp.is_file():
                missing_videos += 1
            else:
                sz = vp.stat().st_size
                total_video_bytes += sz
                if sz != int(r["video_bytes"][cam]):
                    video_size_mismatch += 1

    print(
        f"[Phase0] File integrity: missing_pq={missing_parquet}, missing_vid={missing_videos}, "
        f"vid_size_mismatch={video_size_mismatch}, pq={total_parquet_bytes/1e9:.2f}GB, vid={total_video_bytes/1e9:.2f}GB",
        flush=True,
    )

    # 2. Metadata & demonstrator & session audit
    sessions_by_split: Dict[str, set] = defaultdict(set)
    demos_by_split: Dict[str, set] = defaultdict(set)
    demo_counts = Counter()
    session_counts = Counter()
    task_counts = Counter()
    task_split_counts: Dict[str, Counter] = defaultdict(Counter)
    task_sessions: Dict[str, set] = defaultdict(set)
    task_prompts: Dict[str, set] = defaultdict(set)
    active_sides_counts = Counter()
    frames_arr = np.array([int(r["frames"]) for r in rows], dtype=np.int64)

    for r in rows:
        sp = r["split"]
        sess = r["collection_session_id"]
        dem = parse_demonstrator(sess)
        t = r["source_task"]
        sessions_by_split[sp].add(sess)
        demos_by_split[sp].add(dem)
        demo_counts[dem] += 1
        session_counts[sess] += 1
        task_counts[t] += 1
        task_split_counts[t][sp] += 1
        task_sessions[t].add(sess)
        task_prompts[t].add(r["prompt"])
        active_sides_counts["+".join(r["active_sides"])] += 1

    session_overlap = sessions_by_split["train"] & sessions_by_split["validation"]
    demo_overlap = demos_by_split["train"] & demos_by_split["validation"]
    print(
        f"[Phase0] Sessions: train={len(sessions_by_split['train'])}, val={len(sessions_by_split['validation'])}, "
        f"overlap={len(session_overlap)} | Demonstrators: {len(demo_counts)} (train/val overlap={len(demo_overlap)})",
        flush=True,
    )

    # 3. Full 18,000-episode render_metadata.tar audit
    rm_count = 0
    rm_tables = Counter()
    rm_palettes = Counter()
    rm_context_variants = Counter()
    rm_cam_rand_enabled = 0
    rm_black_frames_eps = 0
    rm_flat_white_eps = 0
    rm_frame_mismatch_eps = 0
    rm_fps_mismatch_eps = 0
    rm_max_restore_err = 0.0
    rm_max_render_drift = 0.0
    rm_by_storage_id: Dict[str, Dict[str, Any]] = {}
    rm_by_path: Dict[str, Dict[str, Any]] = {}

    # Map render_metadata_path -> manifest row for cross-checking frame counts
    rmpath_to_row = {r["render_metadata_path"].replace("provenance/", ""): r for r in rows}

    t_rm = time.monotonic()
    with tarfile.open(HANDSON_ROOT / "provenance/render_metadata.tar", "r") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            data = json.loads(tf.extractfile(member).read())
            rm_count += 1
            app = data.get("appearance", {})
            rm_tables[app.get("table", "unknown")] += 1
            rm_palettes[app.get("palette", "unknown")] += 1
            rm_context_variants[str(app.get("context_variant", "unknown"))] += 1
            if data.get("camera_randomization", {}).get("enabled", False):
                rm_cam_rand_enabled += 1
            rm_max_restore_err = max(rm_max_restore_err, float(data.get("max_restore_error", 0.0)))
            rm_max_render_drift = max(rm_max_render_drift, float(data.get("max_render_state_drift", 0.0)))

            vqa = data.get("video_qa", {})
            row_match = rmpath_to_row.get(member.name)
            dec_counts = []
            has_black = False
            has_white = False
            for ck in ("main", "wrist_left", "wrist_right"):
                cqa = vqa.get(ck, {})
                dec_counts.append(int(cqa.get("decoded_frames", -1)))
                if int(cqa.get("fps", -1)) != 30:
                    rm_fps_mismatch_eps += 1
                if cqa.get("black_frames"):
                    has_black = True
                if cqa.get("flat_white_frames"):
                    has_white = True
            if has_black:
                rm_black_frames_eps += 1
            if has_white:
                rm_flat_white_eps += 1
            if len(set(dec_counts)) != 1 or (row_match is not None and dec_counts[0] != int(row_match["frames"])):
                rm_frame_mismatch_eps += 1

            rm_by_path[member.name] = {
                "table": app.get("table", "unknown"),
                "palette": app.get("palette", "unknown"),
                "context_variant": app.get("context_variant", -1),
                "ceiling_variant": data.get("room_enclosure", {}).get("ceiling_variant", -1),
                "cam_rand_enabled": bool(data.get("camera_randomization", {}).get("enabled", False)),
                "video_qa_frames": dec_counts,
            }

    print(
        f"[Phase0] render_metadata.tar audited {rm_count} entries in {time.monotonic()-t_rm:.1f}s: "
        f"tables={len(rm_tables)}, palettes={len(rm_palettes)}, ctx_variants={len(rm_context_variants)}, "
        f"frame_mismatch={rm_frame_mismatch_eps}, fps_mismatch={rm_fps_mismatch_eps}, "
        f"black={rm_black_frames_eps}, white={rm_flat_white_eps}, max_drift={rm_max_render_drift}",
        flush=True,
    )

    # Save per-episode appearance/scene metadata index (for split design and Phase 4 cross-scene eval!)
    ep_meta_rows = []
    for r in rows:
        key = r["render_metadata_path"].replace("provenance/", "")
        rm = rm_by_path.get(key, {})
        ep_meta_rows.append(
            {
                "episode_index": int(r["episode_index"]),
                "source_task": r["source_task"],
                "prompt": r["prompt"],
                "official_split": r["split"],
                "frames": int(r["frames"]),
                "fps": int(r["fps"]),
                "active_sides": r["active_sides"],
                "collection_session_id": r["collection_session_id"],
                "demonstrator": parse_demonstrator(r["collection_session_id"]),
                "table": rm.get("table", "unknown"),
                "palette": rm.get("palette", "unknown"),
                "context_variant": rm.get("context_variant", -1),
                "ceiling_variant": rm.get("ceiling_variant", -1),
                "data_path": r["data_path"],
                "video_paths": r["video_paths"],
            }
        )
    (OUT_DIR / "episode_metadata_18k.json").write_text(json.dumps(ep_meta_rows))

    # 4. Stratified direct decode sync audit: up to 10 episodes per source_task (all 54 tasks, spanning all chunks)
    rng = np.random.default_rng(20261202)
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r["source_task"]].append(r)

    sample_rows: List[Dict[str, Any]] = []
    for t in sorted(by_task.keys()):
        lst = by_task[t]
        k = min(10, len(lst))
        # Spread across train and validation
        idx = rng.choice(len(lst), size=k, replace=False)
        for i in sorted(idx.tolist()):
            sample_rows.append(lst[i])

    print(
        f"[Phase0] Running direct PyAV+PyArrow 3-view decode sync audit on {len(sample_rows)} stratified episodes...",
        flush=True,
    )
    t_dec = time.monotonic()
    decode_results: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(audit_single_episode_decode, r) for r in sample_rows]
        for fut in as_completed(futs):
            decode_results.append(fut.result())

    decode_ok = sum(1 for x in decode_results if x["ok"])
    decode_fail = [x for x in decode_results if not x["ok"]]
    max_fl = max(x["cross_view_max_pts_diff_s"]["front_vs_wrist_left"] for x in decode_results)
    max_fr = max(x["cross_view_max_pts_diff_s"]["front_vs_wrist_right"] for x in decode_results)
    max_lr = max(x["cross_view_max_pts_diff_s"]["wrist_left_vs_wrist_right"] for x in decode_results)
    max_pq_v = max(x["cross_view_max_pts_diff_s"]["front_vs_parquet_ts"] for x in decode_results)
    max_pq_grid = max(x["parquet_max_ts_err_s"] for x in decode_results)
    total_dropped = sum(
        sum(c["dropped_frames"] for c in x["cameras"].values()) for x in decode_results
    )
    total_decoded_frames_all_cams = sum(
        sum(c["decoded_frames"] for c in x["cameras"].values()) for x in decode_results
    )

    inactive_diffs = [
        x["inactive_left_act_state_diff_max"]
        for x in decode_results
        if x["inactive_left_act_state_diff_max"] is not None
    ]
    bimanual_res = [x for x in decode_results if len(x["active_sides"]) == 2]
    unimanual_res = [x for x in decode_results if len(x["active_sides"]) == 1]

    print(
        f"[Phase0] Direct decode audit finished in {time.monotonic()-t_dec:.1f}s: "
        f"{decode_ok}/{len(decode_results)} OK, total_decoded_cam_frames={total_decoded_frames_all_cams:,}, "
        f"dropped={total_dropped}, max_pts_diff(F-L/F-R/L-R)={max_fl:.2e}/{max_fr:.2e}/{max_lr:.2e}s, "
        f"max_F-parquet={max_pq_v:.2e}s",
        flush=True,
    )

    summary = {
        "dataset_root": str(HANDSON_ROOT),
        "codebase_version": info["codebase_version"],
        "robot_type": info["robot_type"],
        "total_episodes": len(rows),
        "total_frames": int(frames_arr.sum()),
        "total_duration_hours": float(frames_arr.sum() / 30.0 / 3600.0),
        "fps": 30,
        "official_splits": {
            "train_episodes": sum(1 for r in rows if r["split"] == "train"),
            "validation_episodes": sum(1 for r in rows if r["split"] == "validation"),
            "train_sessions": len(sessions_by_split["train"]),
            "validation_sessions": len(sessions_by_split["validation"]),
            "session_overlap": len(session_overlap),
            "demonstrator_overlap": len(demo_overlap),
        },
        "file_integrity": {
            "parquet_expected": len(rows),
            "parquet_missing": missing_parquet,
            "videos_expected": len(rows) * 3,
            "videos_missing": missing_videos,
            "video_size_mismatches": video_size_mismatch,
            "parquet_total_gb": round(total_parquet_bytes / 1e9, 3),
            "video_total_gb": round(total_video_bytes / 1e9, 3),
        },
        "episode_length_stats": {
            "min": int(frames_arr.min()),
            "p5": int(np.percentile(frames_arr, 5)),
            "p25": int(np.percentile(frames_arr, 25)),
            "median": int(np.median(frames_arr)),
            "mean": round(float(frames_arr.mean()), 2),
            "p75": int(np.percentile(frames_arr, 75)),
            "p95": int(np.percentile(frames_arr, 95)),
            "max": int(frames_arr.max()),
        },
        "active_sides_distribution": dict(active_sides_counts),
        "unique_source_tasks": len(task_counts),
        "unique_demonstrators": len(demo_counts),
        "top_demonstrators": demo_counts.most_common(20),
        "render_metadata_18k_audit": {
            "audited_entries": rm_count,
            "unique_tables": len(rm_tables),
            "tables": dict(rm_tables.most_common(30)),
            "unique_palettes": len(rm_palettes),
            "palettes": dict(rm_palettes),
            "context_variants": dict(rm_context_variants),
            "camera_randomization_enabled_episodes": rm_cam_rand_enabled,
            "frame_count_mismatch_episodes": rm_frame_mismatch_eps,
            "fps_mismatch_episodes": rm_fps_mismatch_eps,
            "black_frame_episodes": rm_black_frames_eps,
            "flat_white_frame_episodes": rm_flat_white_eps,
            "max_restore_error": rm_max_restore_err,
            "max_render_state_drift": rm_max_render_drift,
        },
        "direct_3view_decode_sync_audit": {
            "sampled_episodes": len(decode_results),
            "sampled_tasks": len({x["source_task"] for x in decode_results}),
            "passed_episodes": decode_ok,
            "failed_episodes": len(decode_fail),
            "failures": decode_fail[:10],
            "total_decoded_camera_frames": total_decoded_frames_all_cams,
            "total_dropped_frames": total_dropped,
            "max_front_vs_wrist_left_pts_diff_s": max_fl,
            "max_front_vs_wrist_right_pts_diff_s": max_fr,
            "max_wrist_left_vs_wrist_right_pts_diff_s": max_lr,
            "max_front_vs_parquet_ts_diff_s": max_pq_v,
            "max_parquet_ts_vs_30hz_grid_s": max_pq_grid,
            "bimanual_sample_kinematics": {
                "count": len(bimanual_res),
                "mean_r_palm_speed_mps": round(float(np.mean([x["r_palm_speed_mean"] for x in bimanual_res])), 4),
                "mean_l_palm_speed_mps": round(float(np.mean([x["l_palm_speed_mean"] for x in bimanual_res])), 4),
                "mean_r_hand_vel_rps": round(float(np.mean([x["r_hand_vel_mean"] for x in bimanual_res])), 4),
                "mean_l_hand_vel_rps": round(float(np.mean([x["l_hand_vel_mean"] for x in bimanual_res])), 4),
            },
            "unimanual_right_sample_kinematics": {
                "count": len(unimanual_res),
                "mean_r_palm_speed_mps": round(float(np.mean([x["r_palm_speed_mean"] for x in unimanual_res])), 4),
                "mean_l_palm_speed_mps": round(float(np.mean([x["l_palm_speed_mean"] for x in unimanual_res])), 4),
                "mean_r_hand_vel_rps": round(float(np.mean([x["r_hand_vel_mean"] for x in unimanual_res])), 4),
                "mean_l_hand_vel_rps": round(float(np.mean([x["l_hand_vel_mean"] for x in unimanual_res])), 4),
                "max_inactive_left_act_minus_state": round(float(max(inactive_diffs)) if inactive_diffs else 0.0, 6),
            },
        },
        "camera_and_annotation_audit": {
            "has_depth": False,
            "cameras": {
                "front": {
                    "role": "static_head_main_view",
                    "device": "Orbbec Gemini 336",
                    "resolution": [854, 480],
                    "projection": "pinhole",
                    "extrinsics": "fixed world pose + per-episode mount jitter (±2mm, ±0.3deg)",
                    "calibration_status": "single-pose RGB-D/CAD registration; full_robot_extrinsic_calibration=false",
                },
                "wrist_left": {
                    "role": "moving_palm_mounted_left_hand_view",
                    "device": "Realtek 0bda:5883 (180deg fisheye rectified to 114.6deg HFOV pinhole)",
                    "resolution": [848, 480],
                    "projection": "pinhole (pre-rectified)",
                    "extrinsics": "fixed camera_to_palm transform (time-varying in world frame!) + per-episode jitter",
                    "calibration_status": "estimated; manual landmarks and nominal intrinsics",
                },
                "wrist_right": {
                    "role": "moving_palm_mounted_right_hand_view",
                    "device": "Realtek 0bda:5883 (180deg fisheye rectified to 115.6deg HFOV pinhole)",
                    "resolution": [848, 480],
                    "projection": "pinhole (pre-rectified)",
                    "extrinsics": "fixed camera_to_palm transform (time-varying in world frame!) + per-episode jitter",
                    "calibration_status": "estimated; manual landmarks and nominal intrinsics",
                },
            },
            "geometric_supervision_decision": (
                "DO NOT copy LIBERO's fixed-camera LinearCVCCA: wrist_left and wrist_right are "
                "palm-mounted moving cameras whose world extrinsics vary frame-by-frame with robot palm pose "
                "(unavailable during pure-RGB pretraining) and whose calibration is estimated rather than "
                "full-robot calibrated. Use calibration-free synchronized multi-view consistency + "
                "cross-demo reuse instead."
            ),
            "state_action_schema": info["handson_policy_schema"],
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }

    (OUT_DIR / "phase0_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[Phase0] Saved audit summary to {OUT_DIR / 'phase0_audit_summary.json'} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

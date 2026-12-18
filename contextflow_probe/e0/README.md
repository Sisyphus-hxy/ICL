# Experiment 0 — Oracle Object-Centric Behavior Transfer

**Results: see `REPORT.md` (headline: cross_transfer ≈ same_track —
geometry is ~loss-free, control execution is the bottleneck).**

Does a *geometric* object-centric transform of a single GT demonstration
explain cross-layout generalization, given oracle scene poses? Implemented
identically on two LIBERO stacks:

| side | root | env python |
| --- | --- | --- |
| ContextFlow | `contextflow_probe/e0/` | `xvla/env/libero/bin/python` (3.8) |
| BPP | `bpp/experiments/e0_ocbt/` | `bpp/env/bpp/bin/python` (3.10, EGL) |

## Pipeline

1. `ocbt_core.py` (shared, pure numpy) — quat/SE(3) math, `detect_windows`
   (gripper close/open spans), `segment_donor` (approach in manipulated
   frame; carry+`release_margin` in anchor frame; fixture windows anchored
   to the nearest body), `PoseTracker` (pure-pursuit progress + lookahead;
   stitch gates at segment boundaries and at *grip-close* waypoints —
   the finger closes only after the EEF converges to within 10 mm of the
   donor grasp pose; releases stay spatially triggered so the held object
   is never pressed while dwelling; stuck-skip for blocked waypoints).
   Both runners settle the sim ~10 no-op steps after reset before any
   pose is read — post-reset snapshots are unsettled (up to ~7 cm error).
2. `cf_pick_pairs.py` / `pick_pairs.py` — settle all 50 init states, build
   the pairwise max-body-displacement matrix, pick 3 donors by farthest-
   point spread + ~10-16 queries spanning large/small shifts.
3. `cf_record_donor.py` / `extract_donor.py` — replay the verified GT
   episode (CF: init↔episode map; BPP: hdf5 `ee_pos/ee_ori/gripper`
   directly) at its own init state; record `eef_poses` (T,7 wxyz),
   `obj_poses` (T,K,7), `body_names`, `grip_cmd`, `actions`.
4. `cf_run_e0.py` / `run_e0.py` — four arms per (donor, query) pair:
   - `same_replay`: open-loop donor actions at donor init (sanity, 100%)
   - `same_track`: closed-loop track of the *identity* transfer (control
     error only)
   - `cross_raw`: open-loop donor actions at query init (no transfer)
   - `cross_transfer`: closed-loop track of the SE(3)-transferred
     trajectory, anchored per segment to the query scene's live oracle
     poses (lazy fill within the tracker read horizon)
   Track-arm budget `3T+120`; others the suite default.

## Reproduce

```bash
# ContextFlow side (per task)
cd contextflow_probe/e0
PYTHONPATH=. $XVLA/libero/bin/python cf_e0_all.py \
    --tasks libero_spatial:3 --out outputs/e0/cf --n-queries 10
# BPP side (all tasks, 6 workers over free EGL cards 1,3,4)
cd bpp && env/bpp/bin/python experiments/e0_ocbt/bpp_e0_all.py \
    --benchmarks liberogen_spatial_combination liberogen_goal_chain \
    --workers 6 --n-queries 8
# aggregate
python3 e0_report.py --root outputs/e0/cf --csv outputs/e0/cf_summary.csv
python3 e0_report.py --root bpp/experiments/e0_ocbt/outputs/e0 \
    --csv bpp_summary.csv
```

## Output layout

```
outputs/e0/<suite>/<task>/
  donors/dXX_epYYY.npz(+json)            # CF: init idx + episode idx
  donors/demo_XX.npz                     # BPP: hdf5 demo index
  recommended_pairs.json  layout_shifts.json  e0_results.json
  dXX_epYYY/ or qZZ_dXX_epYYY/
    <arm>_trajectory.csv  <arm>_contacts.json  <arm>_objects.npz
    <arm>_result.json
```

`shift_manip` in the report CSV = displacement of the window's manipulated
body between donor and query init; `manip_end_err` = live-vs-donor final
pose of that body.

## Frozen-policy baselines used

- CF: `ContextFlow/logs/eval_full_<suite>.log` per-episode `Success:` lines
  (trial i == init i, same 50 init order, seed 7) →
  `outputs/e0/policy_cf_per_init.json`
- BPP: `experiments/oracle_gt/outputs/<bm>/eval/<task>/query_XX/default/
  result.json` (frozen policy, per query init) →
  `outputs/e0/policy_bpp_per_init.json`

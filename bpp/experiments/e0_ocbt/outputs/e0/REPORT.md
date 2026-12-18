# E0 OCBT — BPP LIBERO-Gen results

Full cross-stack report: `contextflow_probe/e0/REPORT.md`.
Rows: `e0_summary.csv` (2040 runs: 2 benchmarks × 10 tasks ×
3 donors × {same_replay, same_track} + 16 queries × {cross_raw, cross_transfer}).

## Headline

| arm | SR | track_pos mean |
|---|---|---|
| same_replay | 51/60 = 85.0% | 5.4 mm |
| same_track | 31/60 = 51.7% | 6.1 mm |
| cross_raw | 298/960 = 31.0% | 27.4 mm |
| cross_transfer | 462/960 = 48.1% | 9.2 mm |

- cross_transfer ≈ same_track: geometric transfer is ~loss-free; when the
  donor is trackable in its own layout, transfer succeeds 418/496 = 84.3%
  (vs 44/464 = 9.5% when it is not) — the control floor sets the ceiling.
- `same_replay` 85% < 100%: contact-heavy donors are not deterministic
  under open-loop replay; calibrates tracker's slack budget.
- Shift bins (cross_transfer): <2 cm 53.9%, 2–5 cm 45.7%, ≥5 cm 1/57.

## Per-task SR (same_rep / same_trk / x_raw / x_xfer)

See `contextflow_probe/e0` stdout of `e0_report.py --root <this dir>`;
per-run detail in `e0_summary.csv`. Weakest cells (0/48 x_xfer) coincide
with 0/3 same_track donors: `on_the_plate→table_center`,
`on_the_wooden_cabinet→between`, `open_top_drawer→bottle`,
`push_plate→bowl` — control-floor tasks, not transfer failures.

## vs frozen BPP policy (same inits, verified by init-state sha256)

Policy = `oracle_gt/outputs/<bm>/eval/<task>/query_XX/default/result.json`,
50 queries/task; E0 queries overlap at 16/task.

| benchmark | queries | E0 ≥1 donor | policy | union |
|---|---|---|---|---|
| spatial_combination | 160 | 125 | 121 | 157 (98%) |
| goal_chain | 160 | 112 | 137 | 151 (94%) |

Extreme complementarity: `cookie_box→wooden_cabinet` policy 0/50 vs
E0 16/16; `wooden_cabinet→between` and `plate→table_center` E0 0/16 vs
policy ~perfect. goal_chain favors the policy (fixture stages stall the
tracker); spatial favors E0.

## Failure buckets (`failure_classify.py --root <this dir>`)

- `drop_early`: tall carries (`on_the_wooden_cabinet` 48/48) and
  wine-bottle tasks — systematic grasp slip, also present in same_track.
- `stall`: constrained-DOF fixture stages (drawer opens, plate push).
- `success_fail`: trajectory completes, object at donor pose ±3cm, but
  predicate silent — verified on `open_top_drawer…/q01_d00` (bottle within
  7 mm of donor end; drawer is an unrecorded joint, open-gripper pull is
  the failure point). Count as control-execution, not transfer.
- `no_grasp`/`place_miss`: small residual; the premature-grip-close bug
  was fixed (gated close stitches, 10 mm).

## Environment notes

- Runs require EGL: `MUJOCO_EGL_DEVICE_ID` indexes the *physical* device
  and must appear inside `CUDA_VISIBLE_DEVICES`; see `GPU_SLOTS` in
  `bpp_e0_all.py` — composite CUDA strings keep `cuda:0` on an A6000 while
  EGL renders on a free physical card.
- 10 dummy settle steps after every `reset_to_state` are mandatory:
  step-0 poses are ~7 cm off rest and would inject a fake z-shift into Δ
  (this bug zeroed an entire earlier cross_transfer batch).

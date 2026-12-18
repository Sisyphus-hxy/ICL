# E1 · Learning Transferable Behavior Representations

E1 learns to transfer an EEF pose trajectory and gripper commands from a successful donor to a new initial object layout. The main evaluation fits one shared checkpoint per method and benchmark on official training tasks, freezes it, and scores held-out tasks. See [benchmark results and task splits](BENCHMARK_REPORT.md).

## Reproduce the task-disjoint benchmark

Run from the workspace root. The existing E0 native records provide the test demonstrations, recorded initial states and matched E0 traces. To regenerate those records first, use the native driver below. The following preparation commands cover the official training tasks. The ContextFlow action cache reads local LeRobot parquet. The replay matches the first image against the task's reference initial states, tries the nearest three, and retains distinct episodes/layouts that reach the original goal. The BPP fetcher reads up to eight successful episodes with distinct recorded initial states per task from pinned HDF5 files, using byte ranges for remote files. The geometry stage restores the recorded simulator state and filters repeated object layouts.

```bash
CFPY=/data2/huangxiangyun/project/xvla/env/libero/bin/python
BPPPY=bpp/env/bpp/bin/python
E1=contextflow_probe/e1
export PYNPUT_BACKEND=dummy MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ContextFlow/.venv/bin/python "$E1/prepare_cf_train.py" cache --jobs 8
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 \
  "$CFPY" "$E1/prepare_cf_train.py" record --jobs 16
python3 bpp/experiments/e1/prepare_training.py fetch --jobs 16 --episodes 8
(source bpp/scripts/common.sh && "$BPPPY" bpp/experiments/e1/prepare_training.py geometry --jobs 14)
for benchmark in cf bpp; do
  "$BPPPY" "$E1/shared.py" train "$benchmark"
done
"$BPPPY" "$E1/shared.py" evaluate cf --jobs 8
(source bpp/scripts/common.sh && "$BPPPY" "$E1/shared.py" evaluate bpp --jobs 12)
for benchmark in cf bpp; do
  "$BPPPY" "$E1/shared.py" report "$benchmark"
done
(source bpp/scripts/common.sh && "$BPPPY" "$E1/shared_procedures.py")
```

Each benchmark's `shared/<benchmark>/official` directory contains its three shared checkpoints, `task_split.csv`, the episode-level `manifest.json`, and `metrics_summary.csv` for official test tasks. The additional labeled obstacle evaluations use the frozen BPP weights and write to `procedure_tests`. Training samples tasks uniformly, then samples an ordered donor/query pair within each task. All three methods use the same batch size, seed, training pool and update budget. The 16 object slots use lexicographic body-name order within each scene. Zero padding and masked normalization accommodate different object counts. Neither the model nor its normalization uses query GT during inference.

## Earlier task-specific layout comparison

The expanded run covers the eight ContextFlow tasks with verified init/episode mappings, the 20 official BPP unseen entries, and every BPP seen spatial entry with an installed scene and HDF5. The batch driver enumerates tasks from those sources. Each task uses its own weights, two held-out donors and three held-out query layouts. The E0 same-replay and cross-raw controls use the identical episodes and the original simulator action replay. The E0 same-track and cross-transfer results come from the corresponding four-method comparison. The two official BPP splits and the separate seen split are identifiable in both CSV tables. See [the native-task report](NATIVE_REPORT.md).

```bash
python3 contextflow_probe/e1/run_native.py cf --jobs 4
(source bpp/scripts/common.sh && python3 contextflow_probe/e1/run_native.py bpp --jobs 4)
(source bpp/scripts/common.sh && python3 contextflow_probe/e1/run_native.py bpp-seen --jobs 4)
python3 contextflow_probe/e1/native_summary.py
```

The driver resumes at completed stages and saves stage logs in each task directory. The E0 replay controls are in `e0_replay_results.csv`. The summary command verifies the episode partition, case coverage, step counts and success flags and writes `native_metrics_summary.csv` here and `native_e0_summary.csv` under `../e0/`. Native episodes can share the same physical layout. Before splitting, retain the first successful record among geometrically equivalent layouts. Compare all bodies by name with 0.1 mm position and 0.001 rad orientation tolerances. The `duplicate_layout_episodes` field in new split manifests identifies the omitted records and their representatives.

## Reproduce the task-specific pilot

Run from the repository root. The two simulators use separate Python environments. Training uses CPU PyTorch and the rollout workers run state-only MuJoCo. No checkpoint download, policy server or camera is required.

```bash
CFPY=/data2/huangxiangyun/project/xvla/env/libero/bin/python
BPPPY=bpp/env/bpp/bin/python
E1=contextflow_probe/e1
B1=bpp/experiments/e1
export PYNPUT_BACKEND=dummy MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$CFPY" "$E1/prepare_cf.py" --suite libero_goal --task-id 8
# The BPP environment setup is scoped to subshells to keep LIBERO config separate.
(source bpp/scripts/common.sh && "$BPPPY" "$B1/prepare_bpp.py" native)
(source bpp/scripts/common.sh && "$BPPPY" "$B1/prepare_bpp.py" obstacle)
(source bpp/scripts/common.sh && "$BPPPY" "$B1/prepare_clearance.py")
cf_task="$E1/outputs/cf/libero_goal/put_the_bowl_on_the_plate"
bpp_tasks=("$B1/outputs/liberogen_spatial_combination/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin"
           "$B1/outputs/procedural_constraints/obstacle_clearance"
           "$B1/outputs/procedural_demos/obstacle")
"$BPPPY" "$E1/train.py" "$cf_task" "${bpp_tasks[@]}" --seed 7 --steps 800
"$CFPY" "$E1/evaluate.py" "$cf_task"
for task in "${bpp_tasks[@]}"; do
  (source bpp/scripts/common.sh && "$BPPPY" "$E1/evaluate.py" "$task" --workers 4)
done
(source bpp/scripts/common.sh && "$BPPPY" "$E1/evaluate.py" "${bpp_tasks[1]}" --combo-ablation --workers 2)
"$BPPPY" "$E1/summarize.py" "$cf_task" "${bpp_tasks[@]}" --out "$E1/metrics_summary.csv"
```

For another ContextFlow task, pass its suite and task ID to `prepare_cf.py`. For another BPP unseen-view task, pass `--benchmark` and `--task` to `prepare_bpp.py native`. Use a fresh output root (`--out`) to keep a separate experiment.

For checkpoint inference, `predict.py CHECKPOINT DONOR QUERY --out plan.npz` exports world EEF poses and binary gripper commands. The query NPZ needs just `body_names` and `init_obj_poses` in the task's training order. The procedural tasks append the static post pose after the named LIBERO bodies. All 54 cross-layout predictions from the three learned controls were reproduced using this geometry-only query input.

## Data and splitting

- **ContextFlow-LIBERO** uses `init_to_episode.json`, cached original actions and the E0 replay recorder. Include an episode only if its replay achieves the goal. Re-seed every reset before restoring the recorded sim state because reset samples fixture poses outside flattened qpos. Verify settled geometry again for each evaluation attempt.
- **BPP-LIBERO-Gen** uses original unseen-view HDF5 episodes with positive terminal reward and terminal done. Read post-action EEF and fingers from the recording. Recover body poses from simulator states using E0's extractor. Run from the recorded query demo's initial state so its trajectory is independently available for scoring.
- **BPP procedural_demos/obstacle** includes separate narrow/wide executions whose replay passes the goal. Both variants reuse portions of a native source demonstration. Group both by source layout, including the held-out donor and query layouts. This set supports a source-disjoint layout test.
- **BPP procedural_constraints/obstacle_clearance** provides independently executed scripted narrow/wide episodes in each of five post positions. Require per-episode replay validity and pair validation. Train on both procedures at layout 00, narrow at 01 and wide at 02. Reserve the opposite procedure at 01 and 02 for the combination test. Use layout 03 for held-out donors, and both procedures at 04 for the held-out layout test. The generator shares grasp/place primitives and the base robot/object configuration across layouts. The post moves in 5 mm increments.
- Only successful same-task, same-procedure, different-layout episodes form supervised pairs. Pair construction follows episode assignment, all normalization fits use training episodes, and test donors are excluded from training in both roles. The pilot fits models separately per task. The primary benchmark pools training tasks and withholds entire test tasks. Native datasets lack alternative procedure labels. Query trajectories, query episode length, textual procedure labels and execution outcomes are excluded from model inputs.

## Model, arms and metrics

At 192 uniform time samples, a two-layer temporal CNN pools EEF position, xyzw quaternion, binary gripper command, finger qpos and phase into 16 tokens of width 8. A shared two-layer MLP of width 32 predicts a residual per token, conditioned on phase, donor/query initial positions and quaternions and position deltas. Linear interpolation and a two-layer temporal CNN decode the transferred sequence. The reconstruction and transfer losses each sum standardized position MSE, sign-invariant quaternion loss and 0.5 times binary gripper cross-entropy. Identity loss is mean squared latent residual under identical geometry. Adam runs for a fixed 800 updates with batch size 16 and learning rate 0.002.

- **Raw** applies the same residual MLP to 192 raw pose/gripper samples. Its transfer parameter count exactly matches E1 for each task. It uses transfer and identity supervision.
- **AE only** trains the same encoder/decoder on reconstruction and sends the donor reconstruction to the query unchanged. **E1** trains all three modules jointly. Same-track learned plans evaluate reconstruction directly.
- **E0** uses the original per-segment SE(3) transfer and live query anchors during execution. Its offline plan error uses frozen initial-frame deltas. The `executed_*` columns compare the actual closed-loop EEF/gripper trace to independent query GT for every method, including full live E0.
- The learned plans return to donor cadence before execution. All arms use the E0 tracker, donor stitch locations, close gates, reset/10 settle steps, suite minimum horizon and `3T+120` budget. All four methods get the same query reset and donor for an attempt. A deterministic donor-pose initialization supplies the E0 lookahead buffer until each segment is filled. Score task success if the original predicate fires at any step.
- Position error is the mean Euclidean distance, rotation error is geodesic radians, and grip accuracy is sign agreement. Compare plans and realized paths on a uniform normalized-time grid, counting failed/short episodes. Time alignment can penalize different successful speeds. The trajectory tracker controls progress spatially.
- On obstacle tasks, measure minimum bowl-to-post surface clearance at control steps during the donor's transport phase. A fidelity pass requires task success, traversal through that phase, positive measured clearance and assignment to the requested procedure by nearest of the two query GT clearances. This metric is evaluated after execution. Native tasks expose no validated alternative procedures. Their grip-window counts are recorded as a diagnostic.
- `nearest_train_pos_m` is the *oracle* minimum position error obtained by copying any one entire training trajectory on the same grid. It uses query GT only to score the copying hypothesis. It provides a reference for interpreting generalization on small datasets.

Each task-specific pilot directory contains the source manifest, episode records under `layout_XX/<procedure>.npz`, the exact split and pair list, weights/statistics/losses by method, and predictions and E0-format traces under `runs/<split>/<query>/from/<donor>/`. `offline_summary.csv` contains the learned plan metrics. `rollout_results.csv` covers all arms. Its `name` locates the trace relative to that task directory. The summary command checks every planned attempt, path, step count and success bit before aggregating.

The optional combination ablation holds the E1 weights fixed and runs the donor latent with its residual removed. A second control copies the entire training plan with the nearest initial object positions among episodes of the donor's procedure, evaluated with the same donor cadence and stitch gates. Results are stored in `combo_ablation_results.csv`.

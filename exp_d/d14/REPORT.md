# D14 — RLBench Cross-Benchmark Transfer: Final Report

> **Seed & Scope**: `seed=42`, 6 strictly frozen Behavior Encoders (zero encoder retraining/finetuning, zero hyperparameter sweeping, no CF/NoDemo runs). Pre-specified primary multi-source model: **`D13.2-A`**.
> **RLBench-18 Protocol**: 18 PerAct tasks × 10 action-labeled training demos (`180` eps), 25 paired test episodes/task (`N=450/model`, `2,700` closed-loop episodes total). Dual-view `front_rgb + wrist_rgb` (OpenCV upright), frozen DINOv2 Reg-B/14 4×4 (`32×768`, `W=0`, `20 Hz → stride=4 → 5.0 Hz → 0.80 s` chunks), exact `DroidCompactPolicy` (`38.47M`, `D2CompactPolicy` core + 8D proprio MLP + 8D action UNet, `H_pred=16, H_exec=12`), unmodified `MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())`.
> **Cross-Benchmark Parity**: LIBERO Combination (`N=1,000`), LIBERO Goal Chain (`N=1,000`), RoboLab Sim (`N=480`, Isaac Sim `6.0.1.0`), and RLBench-18 (`N=450`, CoppeliaSim V4.1.0).

## 1. Unified Six-Model Cross-Benchmark Main Table

| Model | Pretrain Regime | LIBERO Combo (`N=1000`) | LIBERO Chain (`N=1000`) | LIBERO Mean | RoboLab Sim (`N=480`) | **RLBench-18 (`N=450`)** | **Unseen-Env Avg** `(RL+RLB)/2` | **3-Env Bal Avg** `(LIB+RL+RLB)/3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pure DINO 1.25Hz | None (Frozen DINO) | 36.30% | 40.60% | 38.45% | 41.67% | **1.78%** (8/450) | **21.73%** | **27.30%** |
| LAM_Base (LIBERO-only) | LIBERO-only | 38.10% | 50.20% | 44.15% | 36.04% | **1.78%** (8/450) | **18.91%** | **27.32%** |
| **D3-CellReuse (LIBERO-only)** | LIBERO-only | 44.60% | 52.70% | 48.65% | 42.71% | **2.44%** (11/450) | **22.57%** | **31.27%** |
| D13.2-LAM (LIBERO+DROID) | LIBERO+DROID | 36.80% | 36.20% | 36.50% | 33.96% | **0.89%** (4/450) | **17.43%** | **23.78%** |
| **D13.2-A (Mixed Same-Dom Reuse)** | LIBERO+DROID | 44.00% | 44.50% | 44.25% | 47.50% | **2.00%** (9/450) | **24.75%** | **31.25%** |
| D13.2-D (Mixed Global Reuse) | LIBERO+DROID | 41.50% | 50.00% | 45.75% | 40.62% | **2.67%** (12/450) | **21.64%** | **29.68%** |

![Cross-Benchmark Unified](outputs/figures/fig3_cross_benchmark_unified.png)

### 1.1 Key Cross-Benchmark Contrasts (Reuse, Multi-Source & Raw-Vision Gains)

| Group | Contrast | LIBERO Combo | LIBERO Chain | RoboLab Sim | **RLBench-18 (`N=450`, 95% CI, McNemar p)** | **Unseen-Env Avg Δ (95% CI, p)** | **3-Env Bal Avg Δ (95% CI, p)** |
|---|---|---:|---:|---:|---|---|---|
| Reuse Gain (Single-Dom) | **D3-Reuse − LAM_Base** | +6.50 pp (p=0.0002) | +2.50 pp (p=0.1884) | +6.67 pp (p=0.0014) | **+0.67 pp** (`[-0.89, 2.22]`, p=0.5811) | **+3.67 pp** (`[1.56, 5.76]`, p=0.0012) | **+3.94 pp** (`[2.28, 5.59]`, p=0.0000) |
| Reuse Gain (Multi-Dom Primary) | **D13.2-A − D13.2-LAM** | +7.20 pp (p=0.0000) | +8.30 pp (p=0.0000) | +13.54 pp (p=0.0000) | **+1.11 pp** (`[-0.22, 2.44]`, p=0.1797) | **+7.33 pp** (`[5.03, 9.68]`, p=0.0000) | **+7.47 pp** (`[5.73, 9.2]`, p=0.0000) |
| Reuse Gain (Multi-Dom Global) | **D13.2-D − D13.2-LAM** | +4.70 pp (p=0.0023) | +13.80 pp (p=0.0000) | +6.67 pp (p=0.0038) | **+1.78 pp** (`[0.44, 3.33]`, p=0.0386) | **+4.22 pp** (`[1.9, 6.55]`, p=0.0002) | **+5.90 pp** (`[4.15, 7.6]`, p=0.0000) |
| Multi-Source Gain (Primary) | **D13.2-A − D3-Reuse** | -0.60 pp (p=0.7721) | -8.20 pp (p=0.0000) | +4.79 pp (p=0.0220) | **-0.44 pp** (`[-2.22, 1.33]`, p=0.8036) | **+2.17 pp** (`[0.06, 4.36]`, p=0.0458) | **-0.02 pp** (`[-1.68, 1.61]`, p=0.9812) |
| Multi-Source Gain (Global) | **D13.2-D − D3-Reuse** | -3.10 pp (p=0.0774) | -2.70 pp (p=0.1377) | -2.08 pp (p=0.3481) | **+0.22 pp** (`[-1.33, 1.78]`, p=1.0000) | **-0.93 pp** (`[-3.03, 1.17]`, p=0.3928) | **-1.59 pp** (`[-3.25, 0.01]`, p=0.0514) |
| Multi-Source LAM vs Single LAM | **D13.2-LAM − LAM_Base** | -1.30 pp (p=0.4542) | -14.00 pp (p=0.0000) | -2.08 pp (p=0.3682) | **-0.89 pp** (`[-2.22, 0.22]`, p=0.2891) | **-1.49 pp** (`[-3.69, 0.61]`, p=0.1708) | **-3.54 pp** (`[-5.13, -1.87]`, p=0.0002) |
| Multi-Source A vs D | **D13.2-A − D13.2-D** | +2.50 pp (p=0.1281) | -5.50 pp (p=0.0036) | +6.87 pp (p=0.0020) | **-0.67 pp** (`[-2.22, 0.67]`, p=0.5488) | **+3.10 pp** (`[0.82, 5.28]`, p=0.0070) | **+1.57 pp** (`[-0.17, 3.23]`, p=0.0744) |
| vs Pure DINO | **LAM_Base − Pure DINO** | +1.80 pp (p=0.3663) | +9.60 pp (p=0.0000) | -5.63 pp (p=0.0101) | **+0.00 pp** (`[-1.33, 1.33]`, p=1.0000) | **-2.81 pp** (`[-4.97, -0.67]`, p=0.0128) | **+0.02 pp** (`[-1.67, 1.66]`, p=0.9866) |
| vs Pure DINO | **D3-Reuse − Pure DINO** | +8.30 pp (p=0.0000) | +12.10 pp (p=0.0000) | +1.04 pp (p=0.6400) | **+0.67 pp** (`[-0.67, 2.22]`, p=0.5488) | **+0.85 pp** (`[-1.13, 2.83]`, p=0.3776) | **+3.97 pp** (`[2.44, 5.45]`, p=0.0000) |
| vs Pure DINO | **D13.2-LAM − Pure DINO** | +0.50 pp (p=0.8177) | -4.40 pp (p=0.0188) | -7.71 pp (p=0.0003) | **-0.89 pp** (`[-2.22, 0.22]`, p=0.2891) | **-4.30 pp** (`[-6.42, -2.14]`, p=0.0000) | **-3.52 pp** (`[-5.13, -1.81]`, p=0.0002) |
| vs Pure DINO | **D13.2-A − Pure DINO** | +7.70 pp (p=0.0000) | +3.90 pp (p=0.0383) | +5.83 pp (p=0.0051) | **+0.22 pp** (`[-1.33, 1.78]`, p=1.0000) | **+3.03 pp** (`[0.95, 5.15]`, p=0.0044) | **+3.95 pp** (`[2.31, 5.56]`, p=0.0000) |
| vs Pure DINO | **D13.2-D − Pure DINO** | +5.20 pp (p=0.0055) | +9.40 pp (p=0.0000) | -1.04 pp (p=0.7093) | **+0.89 pp** (`[-0.67, 2.67]`, p=0.4239) | **-0.08 pp** (`[-2.4, 2.32]`, p=0.9604) | **+2.38 pp** (`[0.58, 4.13]`, p=0.0116) |

## 2. Phase 0: Protocol Adaptation & Verification Summary

- **Physical Time Alignment**: Measured `dt = 0.05 s` (`20.0 Hz`), sampled at `stride=4` (`5.0 Hz`, `dt = 0.20 s`), 4 frames = `0.80 s` (`1.25 Hz` chunks), exact match to LIBERO (`20 Hz / 4`) and DROID (`15 Hz / 3`).
- **Camera & DINOv2 4×4 Parity**: `front_rgb + wrist_rgb` verified OpenCV upright (no flip); online `OnlineDINOv2P4x4Encoder` vs cached `caches/dinov2_reg_b14_s1_p4x4_rlbench` parity `mean_cos = 0.999957`, `max_abs = 0.05469` (`PASS`).
- **Gripper Polarity & Control Interface**: Verified `obs.gripper_open == Discrete()` (`1.0 = open`, `0.0 = closed`). 18-task expert action replay under unmodified `MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())`: **17/18 (94.44%)** with **0** simulator/IK exceptions (vs `EndEffectorPoseViaIK` 16/18 with 24 IK errors on `light_bulb_in`, and `EndEffectorPoseViaPlanning` keyframes 15/18).
- **Strict Train / Val / Test Isolation & Exact Variation Pairing**:
  - `train_labeled`: **180** episodes (`10/task`), 100% paired with same-task, same-variation, different-trajectory pure-visual prompts strictly inside `train \ test_prompt_pool`.
  - `val`: **450** episodes (`25/task`), checkpoint selection strictly on val-only internal same-variation cross pairs (`383/450` episodes spanning all 18/18 tasks).
  - `test`: **450** episodes (`25/task`), **450/450 (100%)** paired with disjoint same-variation pure-visual prompts (`443` reserved archive demos + `5` live-generated demos for the 5 variations absent from `train`). Zero actions stored for any prompt-only episode.

## 3. Phase 1 & Phase 2: RLBench-18 Validation & Closed-Loop Results

### 3.1 Offline Validation Selection (Gate 2) & RLBench Closed-Loop Summary

| Model | Best Step | Val Cross MSE8 | Val W/C Ratio | Val Sink Mass | RLBench Overall SR (`N=450`) | Task Macro Avg | Per-Task Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 20000 | 0.013659 | 1.049× | 0.3641 | **1.78%** (8/450) | 1.78% | 3.69 pp |
| **LAM_Base (LIBERO-only)** | 20000 | 0.014012 | 1.005× | 0.3450 | **1.78%** (8/450) | 1.78% | 4.80 pp |
| **D3-CellReuse (LIBERO-only)** | 20000 | 0.013965 | 1.013× | 0.2843 | **2.44%** (11/450) | 2.44% | 3.91 pp |
| **D13.2-LAM (LIBERO+DROID)** | 20000 | 0.013505 | 1.015× | 0.5302 | **0.89%** (4/450) | 0.89% | 2.19 pp |
| **D13.2-A (Mixed Same-Dom Reuse)** | 20000 | 0.014112 | 1.000× | 0.5848 | **2.00%** (9/450) | 2.00% | 4.17 pp |
| **D13.2-D (Mixed Global Reuse)** | 18000 | 0.013538 | 1.013× | 0.5086 | **2.67%** (12/450) | 2.67% | 4.75 pp |

![RLBench Overview](outputs/figures/fig1_rlbench_overview.png)

### 3.2 RLBench-18 Paired Statistical Tests (`N=450` Shared Initial States & Prompts)

| Group | Contrast | A SR | B SR | ΔSR | Bootstrap 95% CI | Paired Flips `A+/B+` (Ties) | Task W/L/T | Exact McNemar `p` | BH-FDR `q` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reuse Gain (Single-Dom) | **D3-Reuse − LAM_Base** | 2.44% | 1.78% | **+0.67 pp** | `[-0.89, 2.22]` | `8/5` (437) | `3/1/14` | 0.5811 | 0.8716 |
| Reuse Gain (Multi-Dom Primary) | **D13.2-A − D13.2-LAM** | 2.00% | 0.89% | **+1.11 pp** | `[-0.22, 2.44]` | `7/2` (441) | `5/1/12` | 0.1797 | 0.8672 |
| Reuse Gain (Multi-Dom Global) | **D13.2-D − D13.2-LAM** | 2.67% | 0.89% | **+1.78 pp** | `[0.44, 3.33]` | `10/2` (438) | `6/1/11` | 0.0386 | 0.4629 |
| Multi-Source Gain (Primary) | **D13.2-A − D3-Reuse** | 2.00% | 2.44% | **-0.44 pp** | `[-2.22, 1.33]` | `7/9` (434) | `2/4/12` | 0.8036 | 1.0000 |
| Multi-Source Gain (Global) | **D13.2-D − D3-Reuse** | 2.67% | 2.44% | **+0.22 pp** | `[-1.33, 1.78]` | `7/6` (437) | `3/2/13` | 1.0000 | 1.0000 |
| Multi-Source LAM vs Single LAM | **D13.2-LAM − LAM_Base** | 0.89% | 1.78% | **-0.89 pp** | `[-2.22, 0.22]` | `2/6` (442) | `1/3/14` | 0.2891 | 0.8672 |
| Multi-Source A vs D | **D13.2-A − D13.2-D** | 2.00% | 2.67% | **-0.67 pp** | `[-2.22, 0.67]` | `4/7` (439) | `1/3/14` | 0.5488 | 0.8716 |
| vs Pure DINO | **LAM_Base − Pure DINO** | 1.78% | 1.78% | **+0.00 pp** | `[-1.33, 1.33]` | `5/5` (440) | `3/2/13` | 1.0000 | 1.0000 |
| vs Pure DINO | **D3-Reuse − Pure DINO** | 2.44% | 1.78% | **+0.67 pp** | `[-0.67, 2.22]` | `7/4` (439) | `3/1/14` | 0.5488 | 0.8716 |
| vs Pure DINO | **D13.2-LAM − Pure DINO** | 0.89% | 1.78% | **-0.89 pp** | `[-2.22, 0.22]` | `2/6` (442) | `0/3/15` | 0.2891 | 0.8672 |
| vs Pure DINO | **D13.2-A − Pure DINO** | 2.00% | 1.78% | **+0.22 pp** | `[-1.33, 1.78]` | `6/5` (439) | `3/2/13` | 1.0000 | 1.0000 |
| vs Pure DINO | **D13.2-D − Pure DINO** | 2.67% | 1.78% | **+0.89 pp** | `[-0.67, 2.67]` | `9/5` (436) | `5/1/12` | 0.4239 | 0.8716 |

### 3.3 Per-Task Closed-Loop Success Rates (`N=25` / Task / Model)

| RLBench Task | Category | Complexity | Var Family | Pure DINO | LAM_Base | D3-Reuse | D13.2-LAM | **D13.2-A*** | D13.2-D | `A − D3` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `close_jar` | precision_grasp_place | medium | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 4.0% | +0.00 pp |
| `insert_onto_square_peg` | precision_insertion | high | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `light_bulb_in` | precision_insertion | high | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `meat_off_grill` | pick_and_place | low | low_var | 4.0% | 4.0% | 4.0% | 4.0% | **0.0%** | 12.0% | -4.00 pp |
| `open_drawer` | articulated_contact | low | low_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `place_cups` | multi_step_long | high | low_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `place_shape_in_shape_sorter` | precision_insertion | medium | low_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `place_wine_at_rack_location` | pick_and_place | medium | low_var | 0.0% | 4.0% | 4.0% | 0.0% | **4.0%** | 4.0% | +0.00 pp |
| `push_buttons` | push_slide_contact | medium | high_var | 0.0% | 0.0% | 8.0% | 0.0% | **0.0%** | 0.0% | -8.00 pp |
| `put_groceries_in_cupboard` | pick_and_place | medium | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `put_item_in_drawer` | multi_step_long | high | low_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `put_money_in_safe` | pick_and_place | medium | low_var | 8.0% | 0.0% | 0.0% | 4.0% | **8.0%** | 0.0% | +8.00 pp |
| `reach_and_drag` | tool_use_push | medium | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `slide_block_to_color_target` | push_slide_contact | low | low_var | 8.0% | 0.0% | 8.0% | 0.0% | **4.0%** | 8.0% | -4.00 pp |
| `stack_blocks` | multi_step_long | high | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `stack_cups` | precision_grasp_place | high | high_var | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% | +0.00 pp |
| `sweep_to_dustpan_of_size` | tool_use_push | low | low_var | 0.0% | 4.0% | 8.0% | 0.0% | **4.0%** | 4.0% | -4.00 pp |
| `turn_tap` | articulated_contact | low | low_var | 12.0% | 20.0% | 12.0% | 8.0% | **16.0%** | 16.0% | +4.00 pp |

![RLBench Per-Task Heatmap](outputs/figures/fig2_rlbench_per_task_heatmap.png)

### 3.4 Transfer Gains by Manipulation Type, Task Complexity & Variation Regime

| Dimension | Group | Tasks (Eps) | Pure DINO | LAM_Base | D3-Reuse | D13.2-LAM | **D13.2-A*** | D13.2-D | `A − D3` | `A − D13.2-LAM` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| category | `articulated_contact` | 2 (50) | 6.00% | 10.00% | 6.00% | 4.00% | **8.00%** | 8.00% | +2.00 pp | +4.00 pp |
| category | `multi_step_long` | 3 (75) | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | 0.00% | +0.00 pp | +0.00 pp |
| category | `pick_and_place` | 4 (100) | 3.00% | 2.00% | 2.00% | 2.00% | **3.00%** | 4.00% | +1.00 pp | +1.00 pp |
| category | `precision_grasp_place` | 2 (50) | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | 2.00% | +0.00 pp | +0.00 pp |
| category | `precision_insertion` | 3 (75) | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | 0.00% | +0.00 pp | +0.00 pp |
| category | `push_slide_contact` | 2 (50) | 4.00% | 0.00% | 8.00% | 0.00% | **2.00%** | 4.00% | -6.00 pp | +2.00 pp |
| category | `tool_use_push` | 2 (50) | 0.00% | 2.00% | 4.00% | 0.00% | **2.00%** | 2.00% | -2.00 pp | +2.00 pp |
| complexity | `high` | 6 (150) | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | 0.00% | +0.00 pp | +0.00 pp |
| complexity | `low` | 5 (125) | 4.80% | 5.60% | 6.40% | 2.40% | **4.80%** | 8.00% | -1.60 pp | +2.40 pp |
| complexity | `medium` | 7 (175) | 1.14% | 0.57% | 1.71% | 0.57% | **1.71%** | 1.14% | +0.00 pp | +1.14 pp |
| n_var_family | `high_var` | 8 (200) | 0.00% | 0.00% | 1.00% | 0.00% | **0.00%** | 0.50% | -1.00 pp | +0.00 pp |
| n_var_family | `low_var` | 10 (250) | 3.20% | 3.20% | 3.60% | 1.60% | **3.60%** | 4.40% | +0.00 pp | +2.00 pp |
| prompt_source | `test_prompt_archive` | 18 (443) | 1.81% | 1.81% | 2.48% | 0.90% | **2.03%** | 2.71% | -0.45 pp | +1.13 pp |
| prompt_source | `test_prompt_live` | 2 (7) | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** | 0.00% | +0.00 pp | +0.00 pp |

### 3.5 Separate Audit of IK, Planner & Simulation Exceptions vs Policy Failures

| Model | Success | Policy Timeout (Active) | Stalled (`<5 cm`) | IK Errors | Planner Errors | Sim Exceptions | Eps w/ Any Exc | Joint-Clip Steps (Eps) | Mean Eval Sink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 8 | 442 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.3887 |
| **LAM_Base (LIBERO-only)** | 8 | 442 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.3737 |
| **D3-CellReuse (LIBERO-only)** | 11 | 439 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.3100 |
| **D13.2-LAM (LIBERO+DROID)** | 4 | 446 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.5596 |
| **D13.2-A (Mixed Same-Dom Reuse)** | 9 | 441 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.6180 |
| **D13.2-D (Mixed Global Reuse)** | 12 | 438 | 0 | 0 | 0 | 0 | 0 | 0 (0) | 0.5547 |

## 4. Core Cross-Benchmark Judgment & Methodological Diagnosis

1. **RLBench-18 Unseen-Simulator Transfer (`N=450/model`)**:
   - Ranking: **`D13.2-D` (2.67%) > `D3-Reuse` (2.44%) > `D13.2-A` (2.00%) > `Pure DINO` (1.78%) = `LAM_Base` (1.78%) > `D13.2-LAM` (0.89%)**. All three Reuse encoders outperform all non-Reuse baselines.
   - Reuse gain on RLBench: `D3-Reuse − LAM_Base = +0.67 pp` (p=0.5811); `D13.2-A − D13.2-LAM = +1.11 pp` (p=0.1797); `D13.2-D − D13.2-LAM = +1.78 pp` (p=0.0386, BH-FDR q=0.4629).
   - Multi-source vs single-domain on RLBench: `D13.2-A − D3-Reuse = -0.44 pp` (`[-2.22, 1.33]`, p=0.8036); `D13.2-D − D3-Reuse = +0.22 pp` (`[-1.33, 1.78]`, p=1.0000).
   - vs Pure DINO 1.25Hz: `D13.2-A − Pure DINO = +0.22 pp` (p=1.0000).
2. **Unseen-Environment Macro Average `(RoboLab Sim + RLBench)/2`**:
   - Highest overall: **`D13.2-A (Mixed Same-Dom Reuse)` (24.75%)**.
   - `D13.2-A` (24.75%) vs `D3-Reuse` (22.57%): **+2.17 pp** (`[0.06, 4.36]`, boot p=0.0458), driven primarily by RoboLab Sim (`+4.79 pp`, p=0.0220) while statistically tied on RLBench (`-0.44 pp`, p=0.8036).
   - `D13.2-D` (21.64%) vs `D3-Reuse` (22.57%): **-0.93 pp** (`[-3.03, 1.17]`, boot p=0.3928).
3. **Three-Environment Balanced Average `(Mean(LIBERO Combo, Chain) + RoboLab Sim + RLBench)/3`**:
   - `D3-CellReuse` (**31.27%**) and `D13.2-A` (**31.25%**) are statistically tied (**-0.02 pp**, `[-1.68, 1.61]`, boot p=0.9812), with `D13.2-A` exceeding `D3-Reuse` in **1/4** individual benchmarks (strong lead in unseen RoboLab Sim `+4.79 pp`, near-tie on LIBERO Combo `-0.60 pp` and RLBench `-0.44 pp`, deficit on LIBERO Chain `-8.20 pp`).
   - `D13.2-D` (29.68%) vs `D3-Reuse` (31.27%): **-1.59 pp** (`[-3.25, 0.01]`, boot p=0.0514), exceeding `D3-Reuse` in **1/4** individual benchmarks (RLBench `+0.22 pp`).
4. **Reuse Consistency Across All 3 Environments**:
   - On 3-Env Balanced Average, Reuse consistently outperforms Pure LAM across both single-source and multi-source pretraining: **+3.94 pp** (`D3 − LAM_Base`, p=0.0000), **+7.47 pp** (`D13.2-A − D13.2-LAM`, p=0.0000), and **+5.90 pp** (`D13.2-D − D13.2-LAM`, p=0.0000).

### 4.1 Methodological Diagnosis: RLBench-18 Low-SR Ceiling & Renderer Parity Audit

- **Renderer Parity Audit (`RenderMode.OPENGL` vs `RenderMode.OPENGL3`)**: PerAct official archives were rendered under `RenderMode.OPENGL`, whereas RLBench's default `CameraConfig` uses `RenderMode.OPENGL3`. Direct verification on `open_drawer` `reset_to_demo` showed `OPENGL3` introduces a severe wrist-camera domain shift (`front MAE=8.26`, `wrist MAE=17.46`, DINOv2 4×4 `wrist mean_cos=0.8003`, `L2=13.38`), whereas switching to **`RenderMode.OPENGL`** restores bit-level parity (`front MAE=0.03`, `wrist MAE=0.06`, DINOv2 4×4 `front mean_cos=0.9999`, `wrist mean_cos=0.9997`, `L2=0.27/0.57`). All 2,700 reported episodes and all 5 live-generated missing-variation prompts were evaluated strictly under `RenderMode.OPENGL`.
- **Why Continuous 20 Hz 10-Demo RLBench-18 Saturates at `0.9%–2.7%` SR** (consistent with E30's `0.56%–1.11%`): (1) **Zero control/sim failure confounds**: all 2,700 episodes recorded `0` IK errors, `0` planner errors, `0` simulator exceptions, `0` stalled episodes, and `0` joint-limit clip steps, with 17/18 (`94.4%`) verified expert replay. (2) **Visual-skip shortcut on distinct-scene tasks (`Val W/C = 1.00–1.05×`)**: unlike RoboLab (where paired opposite-goal tasks share identical initial scenes and force `W/C = 3.7–4.1×`), RLBench's 18 tasks occupy visually distinct tabletop scenes and only 10 training layouts/task exist, allowing `obs_4x4 + proprio_8d` skip connections to memorize training layouts without strongly relying on the visual Demo Prompt for target-variation disambiguation. (3) **3D-precision & variation-scarcity regime**: all 6 models score `0.0%` on `high`-complexity (`6` tasks, `150` eps), `multi_step_long` (`T=400–630`), and `precision_insertion` tasks, and `0.0%–1.0%` on `high_var` tasks (`9–47` variations with only `10` demos/task). All closed-loop successes occur on `low_var` / `low-medium` complexity tasks (`turn_tap` up to `20%`, `meat_off_grill` `12%`, `slide_block` `8%`, `put_money_in_safe` `8%`, `sweep_to_dustpan` `8%`). Consequently, RLBench-18 under 2D-RGB 4×4 dense 20 Hz control operates near a low-SR floor where directional ordering favors all Reuse models (`2.00%–2.67%` vs `0.89%–1.78%`), while individual RLBench pairwise differences carry wide relative confidence intervals.

## 5. Reproducible Artifacts & Commands

- All outputs strictly isolated under `exp_d/d14/outputs/` (`phase0/`, `chunk_caches/`, `policies/`, `eval/`, `tables/`, `figures/`, `d14_summary.json`).
- Single-seed (`seed=42`) caveat: episode-level Bootstrap 95% CIs and McNemar tests quantify rollout sampling uncertainty conditional on the trained weights.
```bash
bash exp_d/d14/run_pipeline.sh
```

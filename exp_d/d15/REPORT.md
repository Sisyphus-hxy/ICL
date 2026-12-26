# D15 — Action-Label Efficiency of Frozen Behavior Encoders: Final Report

> **Scope & Seed**: `seed=42` (single-seed study; zero hyperparameter sweeping; zero modifications to frozen Encoders, Policy architectures, or pure diffusion loss `L_diff`; `H_pred=16, H_exec=12`). Completed **27/27** runs (9 verified historical baselines + 18 newly trained & evaluated).

> **Simulator Parity**: LIBERO Combination & Goal Chain (`N=1,000`: Default 500 + Shifted 500, unmodified 37.54M `D2CompactPolicy`); RoboLab Sim (`N=480`: Default 240 + Shifted 240 on **Isaac Sim 6.0.1 / Isaac Lab 3.0.0b2.post1**, PathTracing `spp=2, maxBounces=2` + OptiX Denoiser, unmodified 38.47M `DroidCompactPolicy`).


## 1. Phase 0: Data Splits, Nesting & Protocol Audit

| Benchmark | Budget | Actual Trajectories | Ratio vs Min | Tasks Covered | Cross-Demo Valid | Min/Max Eps/Task | Total Train Steps (Orig) | Val Eps (Shared) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| combination | `pct005` (5%) | **369** | 1.00× | 164 | 164 | 2/3 | 20,000 (20,000) | 670 |
| combination | `pct010` (10%) | **738** | 2.00× | 164 | 164 | 2/6 | 30,000 (20,000) | 670 |
| combination | `pct020` (20%) | **1,476** | 4.00× | 164 | 164 | 2/11 | 40,000 (20,000) | 670 |
| chain | `pct005` (5%) | **700** | 1.00× | 311 | 311 | 2/3 | 32,178 (32,178) | 1555 |
| chain | `pct010` (10%) | **1,400** | 2.00× | 311 | 311 | 4/5 | 48,267 (32,178) | 1555 |
| chain | `pct020` (20%) | **2,799** | 4.00× | 311 | 311 | 9/9 | 64,356 (32,178) | 1555 |
| robolab | `d05` (5 demos/task) | **50** | 1.00× | 10 | 10 | 5/5 | 20,000 (20,000) | 90 |
| robolab | `d10` (10 demos/task) | **100** | 2.00× | 10 | 10 | 10/10 | 20,000 (20,000) | 90 |
| robolab | `d30` (30 demos/task) | **300** | 6.00× | 10 | 10 | 30/30 | 20,000 (20,000) | 90 |

- **Strict Nesting Verified**: `5% ⊂ 10% ⊂ 20%` globally and per-task on both LIBERO Combination (`369 ⊂ 738 ⊂ 1,476`; note 369/738/1,476 = 5%/10%/20% of E30's nominal `164×45=7,380` pool = 6.06%/12.12%/24.24% of available `6,090` pool, with 30 `train_cov2` tasks capped at 2 episodes) and LIBERO Goal Chain (`700 ⊂ 1,400 ⊂ 2,799` out of `13,995`), and `5 ⊂ 10 ⊂ 30` demos/task (`50 ⊂ 100 ⊂ 300`) on RoboLab Sim.
- **Zero Leakage & Budget-Only Normalizers**: Action/proprio normalizers are fitted strictly on each budget's training episodes only; non-budget actions are never loaded; cross-episode donors are drawn strictly within the budget.
- **Validation Label Accounting**: Shared held-out validation splits (`670` Combo / `1,555` Chain / `90` RoboLab) are used exclusively for `best.pt` selection (identical schedule & selection rule across all 3 models at every budget) and never enter gradients or normalizers.
- **Historical 9-Run Audit**: All 9 historical runs (`all_passed=True`) passed exact parameter count, normalizer, and test episode key alignment verification.


## 2. Master 27-Run Closed-Loop Summary

Figures: `outputs/figures/fig1_action_label_efficiency_curves.png`, `fig2_same_budget_gains.png`, `fig3_mechanism_and_degradation_diagnostics.png`.


### 2.1 LIBERO Combination Unseen-10 (`N=1,000`: Default 500 + Shifted 500)

| Budget (Traj) | Model | Default | Shifted | **Pooled SR** (95% Wilson) | BiB / Non-BiB | CleanGrasp / Post-CSR | `wb/wp/ng` | Val MSE10 | W/C | Sink | Best Step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% (369) | Pure DINO | 35.40% | 37.20% | **36.30%** ([33.4, 39.3]) | 14.0% / 45.9% | 89.0% / 40.8% | 11/527/99 | 0.02728 | 1.687x | 0.0263 | 16000 |
| 5% (369) | D13.2-LAM | 34.20% | 39.40% | **36.80%** ([33.9, 39.8]) | 6.3% / 49.9% | 92.3% / 39.9% | 8/555/69 | 0.02557 | 1.863x | 0.0211 | 14000 |
| 5% (369) | Ours (D13.2-A) | 43.00% | 45.00% | **44.00%** ([41.0, 47.1]) | 13.7% / 57.0% | 93.7% / 47.0% | 8/497/55 | 0.02620 | 1.774x | 0.0012 | 20000 |
| 10% (738) | Pure DINO | 45.20% | 45.00% | **45.10%** ([42.0, 48.2]) | 19.3% / 56.1% | 97.6% / 46.2% | 5/525/19 | 0.02232 | 1.861x | 0.0136 | 30000 |
| 10% (738) | D13.2-LAM | 49.00% | 52.20% | **50.60%** ([47.5, 53.7]) | 16.0% / 65.4% | 97.7% / 51.8% | 0/471/23 | 0.02302 | 1.910x | 0.0120 | 26000 |
| 10% (738) | Ours (D13.2-A) | 50.00% | 51.00% | **50.50%** ([47.4, 53.6]) | 12.7% / 66.7% | 97.2% / 52.0% | 4/467/24 | 0.02133 | 2.162x | 0.0016 | 28000 |
| 20% (1,476) | Pure DINO | 54.80% | 54.00% | **54.40%** ([51.3, 57.5]) | 19.0% / 69.6% | 97.9% / 55.6% | 4/435/17 | 0.01691 | 2.412x | 0.0109 | 36000 |
| 20% (1,476) | D13.2-LAM | 58.40% | 57.80% | **58.10%** ([55.0, 61.1]) | 15.0% / 76.6% | 97.6% / 59.5% | 2/395/22 | 0.01689 | 2.687x | 0.0134 | 40000 |
| 20% (1,476) | Ours (D13.2-A) | 63.60% | 64.60% | **64.10%** ([61.1, 67.0]) | 27.0% / 80.0% | 98.6% / 65.0% | 1/345/13 | 0.01611 | 2.845x | 0.0109 | 32000 |

### 2.2 LIBERO Goal Chain (`N=1,000`: Default 500 + Shifted 500)

| Budget (Traj) | Model | Default | Shifted | **Pooled SR** (95% Wilson) | Step1 | `Step2\|Step1` | `s1_to / g_nsg / s1_reg / ng` | Val MSE10 | W/C | Sink | Best Step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% (700) | Pure DINO | 40.60% | 40.60% | **40.60%** ([37.6, 43.7]) | 68.4% | 59.4% | 255/302/23/14 | 0.01978 | 1.348x | 0.0057 | 32178 |
| 5% (700) | D13.2-LAM | 35.60% | 36.80% | **36.20%** ([33.3, 39.2]) | 64.9% | 55.8% | 257/336/28/10 | 0.01917 | 1.324x | 0.0039 | 29491 |
| 5% (700) | Ours (D13.2-A) | 47.40% | 41.60% | **44.50%** ([41.5, 47.6]) | 76.1% | 58.5% | 284/231/32/8 | 0.01946 | 1.459x | 0.0017 | 29491 |
| 10% (1,400) | Pure DINO | 58.60% | 61.40% | **60.00%** ([56.9, 63.0]) | 87.2% | 68.8% | 239/122/33/6 | 0.01522 | 1.544x | 0.0313 | 45577 |
| 10% (1,400) | D13.2-LAM | 63.00% | 57.20% | **60.10%** ([57.0, 63.1]) | 88.1% | 68.2% | 255/119/25/0 | 0.01558 | 1.522x | 0.0288 | 40215 |
| 10% (1,400) | Ours (D13.2-A) | 57.60% | 55.80% | **56.70%** ([53.6, 59.7]) | 86.0% | 65.9% | 251/138/42/2 | 0.01430 | 1.653x | 0.0112 | 45577 |
| 20% (2,799) | Pure DINO | 60.20% | 58.80% | **59.50%** ([56.4, 62.5]) | 83.4% | 71.3% | 204/163/35/3 | 0.01059 | 1.860x | 0.0374 | 64344 |
| 20% (2,799) | D13.2-LAM | 60.20% | 61.20% | **60.70%** ([57.6, 63.7]) | 87.2% | 69.6% | 243/127/22/1 | 0.01008 | 2.030x | 0.0464 | 58982 |
| 20% (2,799) | Ours (D13.2-A) | 62.40% | 61.80% | **62.10%** ([59.0, 65.1]) | 88.1% | 70.5% | 213/115/47/4 | 0.01047 | 2.064x | 0.0152 | 61663 |

### 2.3 RoboLab Sim on Isaac Sim 6.0.1 (`N=480`: Default 240 + Shifted 240)

| Budget (Traj) | Model | Default | Shifted | **Pooled SR** (95% Wilson) | Val MSE8 | W/C | ND/C | Sink | Best Step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 demos/task (50) | Pure DINO | 42.92% | 11.25% | **27.08%** ([23.3, 31.2]) | 0.01115 | 1.295x | 3.02x | 0.5045 | 19000 |
| 5 demos/task (50) | D13.2-LAM | 39.17% | 8.33% | **23.75%** ([20.2, 27.8]) | 0.01105 | 1.136x | 2.90x | 0.6789 | 16000 |
| 5 demos/task (50) | Ours (D13.2-A) | 40.42% | 11.67% | **26.04%** ([22.3, 30.1]) | 0.01128 | 1.167x | 2.94x | 0.5094 | 14000 |
| 10 demos/task (100) | Pure DINO | 47.08% | 16.25% | **31.67%** ([27.7, 36.0]) | 0.00626 | 2.132x | 5.80x | 0.3907 | 15000 |
| 10 demos/task (100) | D13.2-LAM | 36.67% | 17.50% | **27.08%** ([23.3, 31.2]) | 0.00692 | 1.601x | 5.29x | 0.6162 | 12000 |
| 10 demos/task (100) | Ours (D13.2-A) | 47.08% | 15.83% | **31.46%** ([27.5, 35.8]) | 0.00492 | 2.019x | 7.12x | 0.4854 | 18000 |
| 30 demos/task (300) | Pure DINO | 65.42% | 17.92% | **41.67%** ([37.3, 46.1]) | 0.00252 | 4.096x | 13.79x | 0.2965 | 20000 |
| 30 demos/task (300) | D13.2-LAM | 50.42% | 17.50% | **33.96%** ([29.9, 38.3]) | 0.00255 | 3.065x | 14.59x | 0.5284 | 20000 |
| 30 demos/task (300) | Ours (D13.2-A) | 70.83% | 24.17% | **47.50%** ([43.1, 52.0]) | 0.00246 | 3.681x | 15.15x | 0.5709 | 20000 |

### 2.4 Per-Task Closed-Loop Success Rates Across All Budgets


**LIBERO Combination Per-Task Pooled SR (`N=100/task` = 50 Def + 50 Shf):**

| Task | 5% (DINO / LAM / Ours) | 10% (DINO / LAM / Ours) | 20% (DINO / LAM / Ours) |
|---|---:|---:|---:|
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | 38.0% / 32.0% / 56.0% | 61.0% / 78.0% / 70.0% | 60.0% / 75.0% / 88.0% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | 40.0% / 57.0% / 51.0% | 22.0% / 60.0% / 50.0% | 60.0% / 51.0% / 73.0% |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` [BiB] | 2.0% / 0.0% / 0.0% | 8.0% / 2.0% / 3.0% | 1.0% / 2.0% / 3.0% |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | 43.0% / 76.0% / 65.0% | 82.0% / 82.0% / 77.0% | 81.0% / 89.0% / 89.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` [BiB] | 30.0% / 17.0% / 3.0% | 41.0% / 33.0% / 31.0% | 46.0% / 27.0% / 46.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | 81.0% / 96.0% / 96.0% | 96.0% / 98.0% / 100.0% | 100.0% / 94.0% / 94.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` [BiB] | 10.0% / 2.0% / 38.0% | 9.0% / 13.0% / 4.0% | 10.0% / 16.0% / 32.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | 23.0% / 6.0% / 48.0% | 9.0% / 20.0% / 3.0% | 47.0% / 69.0% / 71.0% |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | 48.0% / 14.0% / 5.0% | 55.0% / 28.0% / 80.0% | 86.0% / 69.0% / 72.0% |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | 48.0% / 68.0% / 78.0% | 68.0% / 92.0% / 87.0% | 53.0% / 89.0% / 73.0% |

**LIBERO Goal Chain Per-Task Pooled SR (`N=100/task` = 50 Def + 50 Shf):**

| Task | 5% (DINO / LAM / Ours) | 10% (DINO / LAM / Ours) | 20% (DINO / LAM / Ours) |
|---|---:|---:|---:|
| `open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove` | 71.0% / 65.0% / 73.0% | 89.0% / 92.0% / 91.0% | 88.0% / 84.0% / 87.0% |
| `open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet` | 55.0% / 39.0% / 57.0% | 80.0% / 84.0% / 75.0% | 54.0% / 62.0% / 71.0% |
| `push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate` | 0.0% / 3.0% / 0.0% | 7.0% / 0.0% / 1.0% | 1.0% / 20.0% / 0.0% |
| `put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl` | 1.0% / 0.0% / 4.0% | 3.0% / 3.0% / 4.0% | 22.0% / 11.0% / 27.0% |
| `put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate` | 55.0% / 40.0% / 48.0% | 71.0% / 64.0% / 48.0% | 62.0% / 70.0% / 52.0% |
| `put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese` | 58.0% / 49.0% / 48.0% | 45.0% / 54.0% / 43.0% | 58.0% / 52.0% / 60.0% |
| `put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl` | 27.0% / 44.0% / 23.0% | 73.0% / 68.0% / 75.0% | 91.0% / 84.0% / 84.0% |
| `put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove` | 11.0% / 41.0% / 49.0% | 77.0% / 68.0% / 61.0% | 56.0% / 71.0% / 74.0% |
| `put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet` | 35.0% / 9.0% / 61.0% | 62.0% / 70.0% / 79.0% | 63.0% / 60.0% / 66.0% |
| `turn_on_the_stove_and_then_put_the_bowl_on_the_stove` | 93.0% / 72.0% / 82.0% | 93.0% / 98.0% / 90.0% | 100.0% / 93.0% / 100.0% |

**RoboLab Sim Per-Task Pooled SR (`N=48/task` = 24 Def + 24 Shf, Isaac Sim 6.0.1):**

| Task | 5 demos/task (DINO / LAM / Ours) | 10 demos/task (DINO / LAM / Ours) | 30 demos/task (DINO / LAM / Ours) |
|---|---:|---:|---:|
| `FoodPacking1BoxesTask` | 43.8% / 35.4% / 18.8% | 50.0% / 62.5% / 45.8% | 64.6% / 66.7% / 58.3% |
| `FoodPacking1CansTask` | 0.0% / 10.4% / 14.6% | 8.3% / 4.2% / 16.7% | 60.4% / 27.1% / 68.8% |
| `FruitsOnionTask` | 20.8% / 6.2% / 12.5% | 50.0% / 22.9% / 45.8% | 62.5% / 37.5% / 58.3% |
| `FruitsOnionToPlateTask` | 54.2% / 39.6% / 41.7% | 43.8% / 31.2% / 39.6% | 43.8% / 33.3% / 54.2% |
| `LargerObjectRaisinBoxInBinTask` | 2.1% / 2.1% / 4.2% | 0.0% / 0.0% / 2.1% | 2.1% / 4.2% / 8.3% |
| `MustardInLeftBinTask` | 62.5% / 52.1% / 50.0% | 54.2% / 41.7% / 50.0% | 45.8% / 47.9% / 52.1% |
| `MustardInRightBinTask` | 2.1% / 0.0% / 0.0% | 41.7% / 27.1% / 47.9% | 41.7% / 22.9% / 56.2% |
| `RubiksCubeTask` | 56.2% / 56.2% / 60.4% | 41.7% / 41.7% / 47.9% | 43.8% / 37.5% / 56.2% |
| `SauceBottlesCrateTask` | 8.3% / 20.8% / 29.2% | 4.2% / 18.8% / 10.4% | 52.1% / 56.2% / 54.2% |
| `SmallerObjectButterInBinTask` | 20.8% / 14.6% / 29.2% | 22.9% / 20.8% / 8.3% | 0.0% / 6.2% / 8.3% |

## 3. Same-Budget Paired Contrasts (Bootstrap 95% CI, Exact McNemar `p`, BH-FDR `q`)

| Benchmark | Budget (Traj) | Contrast | Model A | Model B | `ΔSR` (pp) | Paired Boot 95% CI | `n10/n01` | McNemar `p` | BH-FDR `q` |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| combination | `pct005` (369) | Ours − Pure DINO | 44.00% | 36.30% | **+7.70** | `[+4.10, +11.20]` | 206/129 | 0.0000 | 0.0001 |
| combination | `pct005` (369) | Ours − Mixed LAM | 44.00% | 36.80% | **+7.20** | `[+4.10, +10.30]` | 166/94 | 0.0000 | 0.0000 |
| combination | `pct005` (369) | Mixed LAM − Pure DINO | 36.80% | 36.30% | **+0.50** | `[-2.90, +3.90]` | 153/148 | 0.8177 | 0.9199 |
| combination | `pct010` (738) | Ours − Pure DINO | 50.50% | 45.10% | **+5.40** | `[+2.20, +8.50]` | 159/105 | 0.0011 | 0.0016 |
| combination | `pct010` (738) | Ours − Mixed LAM | 50.50% | 50.60% | **-0.10** | `[-3.10, +2.90]` | 126/127 | 1.0000 | 1.0000 |
| combination | `pct010` (738) | Mixed LAM − Pure DINO | 50.60% | 45.10% | **+5.50** | `[+2.20, +8.70]` | 164/109 | 0.0010 | 0.0016 |
| combination | `pct020` (1,476) | Ours − Pure DINO | 64.10% | 54.40% | **+9.70** | `[+6.40, +13.10]` | 196/99 | 0.0000 | 0.0000 |
| combination | `pct020` (1,476) | Ours − Mixed LAM | 64.10% | 58.10% | **+6.00** | `[+2.70, +9.30]` | 172/112 | 0.0004 | 0.0010 |
| combination | `pct020` (1,476) | Mixed LAM − Pure DINO | 58.10% | 54.40% | **+3.70** | `[+0.50, +6.90]` | 154/117 | 0.0286 | 0.0367 |
| chain | `pct005` (700) | Ours − Pure DINO | 44.50% | 40.60% | **+3.90** | `[+0.40, +7.40]` | 188/149 | 0.0383 | 0.0929 |
| chain | `pct005` (700) | Ours − Mixed LAM | 44.50% | 36.20% | **+8.30** | `[+4.70, +11.90]` | 215/132 | 0.0000 | 0.0001 |
| chain | `pct005` (700) | Mixed LAM − Pure DINO | 36.20% | 40.60% | **-4.40** | `[-8.00, -0.80]` | 146/190 | 0.0188 | 0.0848 |
| chain | `pct010` (1,400) | Ours − Pure DINO | 56.70% | 60.00% | **-3.30** | `[-6.60, +0.00]` | 120/153 | 0.0526 | 0.0946 |
| chain | `pct010` (1,400) | Ours − Mixed LAM | 56.70% | 60.10% | **-3.40** | `[-6.60, -0.30]` | 114/148 | 0.0413 | 0.0929 |
| chain | `pct010` (1,400) | Mixed LAM − Pure DINO | 60.10% | 60.00% | **+0.10** | `[-3.00, +3.30]` | 130/129 | 1.0000 | 1.0000 |
| chain | `pct020` (2,799) | Ours − Pure DINO | 62.10% | 59.50% | **+2.60** | `[-0.60, +5.80]` | 144/118 | 0.1223 | 0.1835 |
| chain | `pct020` (2,799) | Ours − Mixed LAM | 62.10% | 60.70% | **+1.40** | `[-2.20, +4.90]` | 168/154 | 0.4688 | 0.5972 |
| chain | `pct020` (2,799) | Mixed LAM − Pure DINO | 60.70% | 59.50% | **+1.20** | `[-2.30, +4.60]` | 160/148 | 0.5309 | 0.5972 |
| robolab | `d05` (50) | Ours − Pure DINO | 26.04% | 27.08% | **-1.04** | `[-5.00, +2.92]` | 45/50 | 0.6817 | 0.7670 |
| robolab | `d05` (50) | Ours − Mixed LAM | 26.04% | 23.75% | **+2.29** | `[-1.46, +6.25]` | 50/39 | 0.2891 | 0.3717 |
| robolab | `d05` (50) | Mixed LAM − Pure DINO | 23.75% | 27.08% | **-3.33** | `[-6.88, +0.21]` | 30/46 | 0.0846 | 0.1270 |
| robolab | `d10` (100) | Ours − Pure DINO | 31.46% | 31.67% | **-0.21** | `[-4.58, +3.96]` | 53/54 | 1.0000 | 1.0000 |
| robolab | `d10` (100) | Ours − Mixed LAM | 31.46% | 27.08% | **+4.38** | `[-0.42, +8.96]` | 76/55 | 0.0802 | 0.1270 |
| robolab | `d10` (100) | Mixed LAM − Pure DINO | 27.08% | 31.67% | **-4.58** | `[-8.96, -0.21]` | 46/68 | 0.0487 | 0.1096 |
| robolab | `d30` (300) | Ours − Pure DINO | 47.50% | 41.67% | **+5.83** | `[+1.87, +9.79]` | 61/33 | 0.0051 | 0.0152 |
| robolab | `d30` (300) | Ours − Mixed LAM | 47.50% | 33.96% | **+13.54** | `[+9.17, +17.92]` | 95/30 | 0.0000 | 0.0000 |
| robolab | `d30` (300) | Mixed LAM − Pure DINO | 33.96% | 41.67% | **-7.71** | `[-11.87, -3.54]` | 33/70 | 0.0003 | 0.0015 |

## 4. Cross-Budget Label-Saving Tests & Action-Label Efficiency Ratios (No Extrapolation)

### 4.1 Direct Cross-Budget Paired Contrasts (`Ours @ Low Budget` vs `Baseline @ Higher Budget`)

| Benchmark | Ours Budget (Traj) | Baseline @ Budget (Traj) | Label Ratio | Ours SR | Base SR | `ΔSR` (pp) | Paired 95% CI | McNemar `p` | BH-FDR `q` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| combination | `pct005` (369) | Pure DINO @ `pct010` (738) | **2.00×** | 44.00% | 45.10% | **-1.10** | `[-4.70, +2.60]` | 0.6007 | 0.6007 |
| combination | `pct005` (369) | D13.2-LAM @ `pct010` (738) | **2.00×** | 44.00% | 50.60% | **-6.60** | `[-9.90, -3.20]` | 0.0001 | 0.0002 |
| combination | `pct005` (369) | Pure DINO @ `pct020` (1,476) | **4.00×** | 44.00% | 54.40% | **-10.40** | `[-14.20, -6.60]` | 0.0000 | 0.0000 |
| combination | `pct005` (369) | D13.2-LAM @ `pct020` (1,476) | **4.00×** | 44.00% | 58.10% | **-14.10** | `[-17.60, -10.50]` | 0.0000 | 0.0000 |
| combination | `pct010` (738) | Pure DINO @ `pct020` (1,476) | **2.00×** | 50.50% | 54.40% | **-3.90** | `[-7.20, -0.60]` | 0.0232 | 0.0279 |
| combination | `pct010` (738) | D13.2-LAM @ `pct020` (1,476) | **2.00×** | 50.50% | 58.10% | **-7.60** | `[-11.00, -4.20]` | 0.0000 | 0.0000 |
| chain | `pct005` (700) | Pure DINO @ `pct010` (1,400) | **2.00×** | 44.50% | 60.00% | **-15.50** | `[-19.20, -11.90]` | 0.0000 | 0.0000 |
| chain | `pct005` (700) | D13.2-LAM @ `pct010` (1,400) | **2.00×** | 44.50% | 60.10% | **-15.60** | `[-19.10, -12.10]` | 0.0000 | 0.0000 |
| chain | `pct005` (700) | Pure DINO @ `pct020` (2,799) | **4.00×** | 44.50% | 59.50% | **-15.00** | `[-18.70, -11.40]` | 0.0000 | 0.0000 |
| chain | `pct005` (700) | D13.2-LAM @ `pct020` (2,799) | **4.00×** | 44.50% | 60.70% | **-16.20** | `[-20.10, -12.40]` | 0.0000 | 0.0000 |
| chain | `pct010` (1,400) | Pure DINO @ `pct020` (2,799) | **2.00×** | 56.70% | 59.50% | **-2.80** | `[-6.20, +0.40]` | 0.1164 | 0.1164 |
| chain | `pct010` (1,400) | D13.2-LAM @ `pct020` (2,799) | **2.00×** | 56.70% | 60.70% | **-4.00** | `[-7.50, -0.40]` | 0.0306 | 0.0367 |
| robolab | `d10` (100) | Pure DINO @ `d30` (300) | **3.00×** | 31.46% | 41.67% | **-10.21** | `[-14.58, -5.83]` | 0.0000 | 0.0001 |
| robolab | `d10` (100) | D13.2-LAM @ `d30` (300) | **3.00×** | 31.46% | 33.96% | **-2.50** | `[-7.50, +2.50]` | 0.3755 | 0.4505 |
| robolab | `d05` (50) | Pure DINO @ `d10` (100) | **2.00×** | 26.04% | 31.67% | **-5.62** | `[-10.62, -0.83]` | 0.0293 | 0.0440 |
| robolab | `d05` (50) | D13.2-LAM @ `d10` (100) | **2.00×** | 26.04% | 27.08% | **-1.04** | `[-5.83, +3.75]` | 0.7327 | 0.7327 |
| robolab | `d05` (50) | Pure DINO @ `d30` (300) | **6.00×** | 26.04% | 41.67% | **-15.62** | `[-20.83, -10.42]` | 0.0000 | 0.0000 |
| robolab | `d05` (50) | D13.2-LAM @ `d30` (300) | **6.00×** | 26.04% | 33.96% | **-7.92** | `[-12.92, -2.92]` | 0.0027 | 0.0055 |

### 4.2 Observed-Range Action-Label Efficiency Ratios (Piecewise-Linear Interpolation, 2,000-Resample Paired Bootstrap)

| Benchmark | Ours Point (Traj, SR) | Baseline | Baseline Curve SRs | Point Eff. Ratio | Boot 95% CI (Capped) | `P(≥2×)` | `P(≥3×)` | `P(≥4×)` | `P(>max obs)` |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| combination | `pct005` (369, 44.00%) | Pure DINO | 36.3% / 45.1% / 54.4% | **1.88x** | `[1.52x, 2.49x]` | 29.0% | 0.1% | 0.0% | 0.0% |
| combination | `pct010` (738, 50.50%) | Pure DINO | 36.3% / 45.1% / 54.4% | **1.58x** | `[1.29x, 1.92x]` | 1.0% | 0.0% | 0.0% | 0.9% |
| combination | `pct005` (369, 44.00%) | D13.2-LAM | 36.8% / 50.6% / 58.1% | **1.52x** | `[1.30x, 1.76x]` | 0.0% | 0.0% | 0.0% | 0.0% |
| combination | `pct010` (738, 50.50%) | D13.2-LAM | 36.8% / 50.6% / 58.1% | **1.00x** | `[0.89x, 1.36x]` | 0.0% | 0.0% | 0.0% | 0.0% |
| chain | `pct005` (700, 44.50%) | Pure DINO | 40.6% / 60.0% / 59.5% | **1.20x** | `[1.02x, 1.36x]` | 0.0% | 0.0% | 0.0% | 0.0% |
| chain | `pct010` (1,400, 56.70%) | Pure DINO | 40.6% / 60.0% / 59.5% | **0.92x** | `[0.84x, 1.00x]` | 0.0% | 0.0% | 0.0% | 0.5% |
| chain | `pct005` (700, 44.50%) | D13.2-LAM | 36.2% / 60.1% / 60.7% | **1.35x** | `[1.21x, 1.48x]` | 0.0% | 0.0% | 0.0% | 0.0% |
| chain | `pct010` (1,400, 56.70%) | D13.2-LAM | 36.2% / 60.1% / 60.7% | **0.93x** | `[0.87x, 1.00x]` | 0.0% | 0.0% | 0.0% | 0.1% |
| robolab | `d05` (50, 26.04%) | Pure DINO | 27.1% / 31.7% / 41.7% | **<1.00x (below min obs)** | `[<1.00x, 1.62x]` | 1.1% | 0.0% | 0.0% | 0.0% |
| robolab | `d10` (100, 31.46%) | Pure DINO | 27.1% / 31.7% / 41.7% | **0.98x** | `[0.50x, 1.64x]` | 0.1% | 0.0% | 0.0% | 0.0% |
| robolab | `d05` (50, 26.04%) | D13.2-LAM | 23.8% / 27.1% / 34.0% | **1.69x** | `[<1.00x, 3.67x]` | 30.8% | 8.5% | 1.7% | 0.1% |
| robolab | `d10` (100, 31.46%) | D13.2-LAM | 23.8% / 27.1% / 34.0% | **2.27x** | `[0.98x, >3.00x]` | 66.3% | 17.4% | 0.0% | 15.8% |

## 5. Mechanism Analysis & Scaling of Reuse Advantage

### 5.1 Does the Reuse / Encoder Advantage Widen at Lower Action-Label Budgets? (Low − High DiD)

| Contrast (Low − High Budget) | Gain @ Low (pp) | Gain @ High (pp) | DiD `Low − High` (pp) | 95% Boot CI | Sign-Flip Perm `p` |
|---|---:|---:|---:|---|---:|
| `combination_ours_vs_lam_low_minus_high` (`pct005` vs `pct020`) | +7.20 | +6.00 | **+1.20** | `[-3.20, +5.60]` | 0.6120 |
| `combination_ours_vs_dino_low_minus_high` (`pct005` vs `pct020`) | +7.70 | +9.70 | **-2.00** | `[-6.30, +2.40]` | 0.4030 |
| `chain_ours_vs_lam_low_minus_high` (`pct005` vs `pct020`) | +8.30 | +1.40 | **+6.90** | `[+1.90, +11.90]` | 0.0061 |
| `chain_ours_vs_dino_low_minus_high` (`pct005` vs `pct020`) | +3.90 | +2.60 | **+1.30** | `[-3.50, +6.10]` | 0.6288 |
| `robolab_ours_vs_lam_low_minus_high` (`d05` vs `d30`) | +2.29 | +13.54 | **-11.25** | `[-17.29, -5.21]` | 0.0007 |
| `robolab_ours_vs_dino_low_minus_high` (`d05` vs `d30`) | -1.04 | +5.83 | **-6.88** | `[-12.29, -1.25]` | 0.0176 |

### 5.2 LIBERO Goal Chain Paired `both_step1` Conditional Step-2 Decomposition

| Budget | Contrast | Overall `ΔSR` | `both_s1` N | Ours-only / Base-only S1 | `both_s1` Ours / Base | `ΔStep2` (95% CI, McNemar `p`) |
|---|---|---:|---:|---:|---:|---|
| `pct005` (700) | Ours − Pure DINO | +3.90 pp | 583 | 178 / 101 | 58.0% / 60.7% | -2.74 pp (`[-7.20, +1.72]`, p=0.2608) |
| `pct005` (700) | Ours − Mixed LAM | +8.30 pp | 540 | 221 / 109 | 56.9% / 57.0% | -0.19 pp (`[-4.63, +4.26]`, p=1.0000) |
| `pct010` (1,400) | Ours − Pure DINO | -3.30 pp | 767 | 93 / 105 | 67.4% / 71.5% | -4.04 pp (`[-7.43, -0.65]`, p=0.0215) |
| `pct010` (1,400) | Ours − Mixed LAM | -3.40 pp | 777 | 83 / 104 | 67.8% / 70.9% | -3.09 pp (`[-6.31, +0.26]`, p=0.0792) |
| `pct020` (2,799) | Ours − Pure DINO | +2.60 pp | 772 | 109 / 62 | 70.7% / 72.3% | -1.55 pp (`[-4.66, +1.55]`, p=0.3692) |
| `pct020` (2,799) | Ours − Mixed LAM | +1.40 pp | 793 | 88 / 79 | 69.1% / 70.5% | -1.39 pp (`[-4.92, +2.02]`, p=0.4807) |

## 6. Direct Answers to D15 Research Questions, Degradation Analysis & Limitations

### 6.1 Does Ours (`D13.2-A`) Achieve 2× / 3× / 4× Action-Label Efficiency?
- **No uniform 2×–4× label saving holds across all three benchmarks; efficiency gains are strongly benchmark- and regime-dependent**:
  - **LIBERO Combination (strongest label-efficiency & scaling gain)**: Ours at **5% (369 traj, 44.00%)** nearly matches `Pure DINO` at **10% (738 traj, 45.10%)** (`Δ=-1.10 pp, p=0.6007`; observed-range interpolated efficiency ratio **1.88×**, paired bootstrap 95% CI `[1.52×, 2.49×]`, `P(≥2×)=29.0%`, `P(≥3×)=0.1%`). At **10% (738 traj, 50.50%)**, Ours achieves **1.58×** vs `Pure DINO` (`[1.29×, 1.92×]`), and at **20% (1,476 traj, 64.10%)**, Ours beats `Pure DINO 20%` by **+9.70 pp (`q<0.0001`)** and `D13.2-LAM 20%` by **+6.00 pp (`q=0.0010`)**. Against `D13.2-LAM`, Ours 5% yields **1.52×** (`[1.30×, 1.76×]`), while 10% ties (`50.5%` vs `50.6%`). No 3× or 4× saving is supported within the observed range.
  - **LIBERO Goal Chain (modest low-budget gain + highest 20% ceiling, no 2×–4× saving)**: At **5% (700 traj)**, Ours (**44.50%**) beats `Pure DINO` (40.60%, `+3.90 pp, p=0.0383`) and `D13.2-LAM` (36.20%, `+8.30 pp, q=0.0001`), giving **1.20×** (`[1.02×, 1.36×]`) vs DINO and **1.35×** (`[1.21×, 1.48×]`) vs LAM. Because both baselines jump sharply to ~60% at 10% (`1,400` traj), `Ours 5%` does NOT approach `DINO/LAM 10%` (`-15.5 pp`, `P(≥2×)=0%`). At 10%, Ours dips to `56.70%` (`-3.3/-3.4 pp` vs DINO/LAM, `q=0.095/0.093`), then recovers to **#1 at 20% (62.10%)** while DINO (`59.50%`) and LAM (`60.70%`) saturate.
  - **RoboLab Sim on Isaac Sim 6.0.1 (~2.3× vs Mixed LAM, NO 3× saving vs Pure DINO)**: Ours at **10 demos/task (100 traj, 31.46%)** is within `-2.50 pp (p=0.3755)` of `D13.2-LAM` at **30 demos/task (300 traj, 33.96%)** (point ratio **2.27×**, 95% CI `[0.98×, >3.00×]`, `P(≥2×)=66.3%`, `P(≥3×)=17.4%`), and Ours at `5 demos/task` (26.04%) achieves **1.69×** (`[1.00×, 3.67×]`) vs LAM. However, vs `Pure DINO`, Ours ties at `5 demos` (`26.04%` vs `27.08%`, `p=0.68`) and `10 demos` (`31.46%` vs `31.67%`, `p=1.00`), falling `-10.21 pp (q=0.0001)` short of `Pure DINO 30 demos` (`41.67%`), before pulling ahead at `30 demos` (**47.50%**, `+5.83 pp, q=0.0152` vs DINO; `+13.54 pp, q<0.0001` vs LAM).

### 6.2 Degradation Mechanisms Across Budgets
- **LIBERO Combination**: Lowering labels from 20% → 5% degrades `Val MSE10` (`0.0161 → 0.0262` for Ours) and `W/C` (`2.85× → 1.77×`), with the main closed-loop failure shifting from post-grasp placement (`wp`: `345 → 497`) to approach/grasp failures (`ng`: `13 → 55` for Ours vs `17 → 99` for DINO). At 20%, Ours unlocks a sharp **BiB** jump (`27.0%` vs DINO `19.0%` / LAM `15.0%`) and **80.0% Non-BiB** (`Post-Grasp CSR = 65.0%`), showing that structured Reuse tokens improve both low-data sample efficiency and high-data spatial precision.
- **LIBERO Goal Chain**: At 5%, Ours leads primarily via superior **Step 1 completion** (`76.1%` vs DINO `68.4%` / LAM `64.9%`, cutting `grasp_no_sg` from `302/336` down to `231`), while `Step2|Step1` is similar across models (`58.5%` vs `59.4%/55.8%`). At 10%, paradoxically, Ours achieves the **best offline metrics** (`Val MSE10=0.01430` vs `0.01522/0.01558`, highest `W/C=1.653×`, lowest `Sink=0.0112`), yet closed-loop `both_step1` conditional Step-2 completion trails DINO by `-4.04 pp (p=0.0215)` and `s1_reg` rises to `42` — consistent with single-seed rollout/compounding variance plus D13.2-A's same-domain E0-native gating bottleneck previously noted in D13.2 (where global Reuse D13.2-D reached 50.0% at 5% vs D13.2-A's 44.5%). At 20%, Ours attains the highest Step 1 (`88.1%`), lowest `grasp_no_sg` (`115`), lowest `Sink` (`0.0152`), highest `W/C` (`2.064×`), and highest Pooled SR (`62.10%`).
- **RoboLab Sim (8D Joint-Delta Control)**: Below 30 demos/task (`d10=100`, `d05=50`), ALL three encoders suffer severe action-space starvation: `Val MSE8` increases **4.5×** (`0.0025 → 0.0111–0.0113`), `W/C` collapses from `3.1–4.1×` down to `1.14–1.29×` (near demo-agnosticism), and `Shifted SR` drops to `8.3%–11.7%` at `d05`. Even at `d10`, Ours already yields the lowest `Val MSE8` (`0.00492` vs DINO `0.00626` / LAM `0.00692`), but scarce 8D motor coverage caps closed-loop execution until `d30`, where Ours separates strongly on both Default (`70.8%` vs `65.4%/50.4%`) and Shifted (`24.2%` vs `17.9%/17.5%`). Notably, `D13.2-LAM` exhibits elevated `Sink Mass` (`0.53–0.68`) across all RoboLab budgets, aligning with its persistent closed-loop deficit.

### 6.3 Does Reuse Advantage Widen as Labels Decrease, and Does Ours Always Exceed Pure DINO?
- **Reuse Advantage (`Ours − Mixed LAM`) vs Action Budget**: **Mixed / benchmark-dependent** rather than monotonic:
  - **Goal Chain**: **Widens significantly as labels decrease** (`+8.30 pp` at 5% vs `+1.40 pp` at 20%; `DiD = +6.90 pp`, 95% CI `[+1.90, +11.90]`, `perm p = 0.0061`).
  - **Combination**: **Broadly preserved at both ends** (`+7.20 pp` at 5%, `-0.10 pp` at 10%, `+6.00 pp` at 20%; `DiD 5%−20% = +1.20 pp`, `p = 0.612`).
  - **RoboLab Sim**: **Narrows as labels decrease (widens as labels increase)** (`+2.29 pp` at 5 demos → `+4.38 pp` at 10 demos → `+13.54 pp` at 30 demos; `DiD low−high = -11.25 pp`, 95% CI `[-17.29, -5.21]`, `perm p = 0.0007`), because extreme low-data joint-control bottlenecks compress all models at 50–100 demos.
- **Consistency vs Pure DINO**: Ours (`D13.2-A`) exceeds `Pure DINO 1.25Hz` in **6/9** `(benchmark, budget)` cells (and exceeds `D13.2-LAM` in **7/9** cells): strictly superior on **3/3** Combination budgets (`+5.4` to `+9.7 pp`, all BH-FDR `q ≤ 0.0016`), superior at **2/3** Goal Chain budgets (5% `+3.9 pp`, 20% `+2.6 pp`; behind at 10% `-3.3 pp`), and statistically tied at RoboLab 5/10 demos (`-1.0 / -0.2 pp`) before winning decisively at 30 demos (`+5.83 pp, q = 0.0152`). Thus Ours does **not** strictly dominate Pure DINO at every single cut-point, particularly in extreme low-data 8D joint control (`RoboLab d05/d10`) and Chain 10%.

### 6.4 Single-Seed & Methodological Limitations
- **Single-Seed Limitation (`seed=42`)**: All 27 runs use `seed=42` per D15 protocol. Paired episode-level bootstrap CIs, exact McNemar tests, and sign-flip permutation DiD tests accurately quantify rollout sampling uncertainty conditional on the trained weights, but cannot separate training-seed variance (which can easily span `±2–4 pp` on single-seed diffusion policies, e.g., potentially contributing to the Chain 10% dip vs offline MSE superiority).
- **Observed-Range Boundary**: All efficiency ratios are strictly piecewise-linear interpolations within observed trajectory budgets (`[369, 1476]` Combo, `[700, 2799]` Chain, `[50, 300]` RoboLab) with zero extrapolation.
- **Artifacts**: All CSV tables (`outputs/tables/table1..table6`), full JSON (`outputs/d15_summary.json`), and publication figures (`outputs/figures/fig1..fig4.{png,pdf}`) are isolated under `exp_d/d15/`.

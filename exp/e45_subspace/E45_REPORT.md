# E45 Report — Subspace-Decoupled Cross-Demo Reuse & Unconditional Prefix Orthogonality on Residual WholeVid

- **Directory**: `/data4/buaahuangxiangyun/project/icl/exp/e45_subspace`
- **Summary JSON**: [e45_summary.json](file:///data4/buaahuangxiangyun/project/icl/exp/e45_subspace/outputs/e45_summary.json)
- **Protocol**: Single seed (`seed=42`), unlabeled 3-dataset video pretraining (21,885 train episodes, zero actions/labels), residual `WholeVidBehaviorEncoder` (`z_op = z_op_loc + T_traj(...)`, zero-init residual, `z_ctx` untouched), unmodified downstream `156.1M X_Res_Vis` trained on 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`) on `N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`.

## 1. Pretraining Summary (16K Steps, `seed=42`, BF16 Forward + FP32 Loss)

| Arm | Local Base | `W / H` | `T_traj` Params | Final `fwd` | Final `st_fwd` | Final `pref` | Final `anc` | `u_mean (u>0.05)` | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `e45_ctrl_e34d_singlevid` | `e34_d` | `W=6, H=5` | 9,724,584 | 0.1963 | 0.0000 | 0.0099 | 0.0550 | 0.000 (0%) | no bgate |
| `e45_subspace_w4` | `rel_reuse_v2` | `W=4, H=3` | 9,724,536 | 0.1928 | 0.1662 | 0.0024 | 0.0705 | 0.153 (65%) | no bgate |
| `e45_subspace_bgate_w6` | `rel_reuse_v2` | `W=6, H=5` | 10,170,025 | 0.1948 | 0.1749 | 0.0031 | 0.0602 | 0.076 (45%) | tau_gate=0.07, step4K c=0.300 |

## 2. Mandatory Offline Space Audit & Hard Compute Gate (`N=615` Multi-`A` Val, `n_perm=500`)

Hard compute gate for `e45_subspace_w4` and `e45_subspace_bgate_w6`: `eRank (ph) >= 85.0` AND `Pick->A@1 >= 94.0%`. (`e45_ctrl_e34d_singlevid` is evaluated on Combination unconditionally for the attribution test.)

| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` (`Slot0` / `Slots1..3`) | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E34-D` (ref) | 96.6% | 2.4% (13.4%) | 79.0% | 43.8% | 100.43 (— / —) | 2.102 / 1.550 | 0.3605 / 0.2358 | 0.193 / 0.279 / 1.44 | ref |
| `E42 WholeVid-RelReuse v1 (W=4)` (ref) | 97.8% | 6.6% (28.0%) | 69.4% | 45.4% | 144.09 (— / —) | 2.140 / 1.609 | 0.4172 / 0.2521 | 0.212 / 0.299 / 1.41 | ref |
| `E42 WholeVid-RelReuse v3 (W=6)` (ref) | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.93 (— / —) | 2.155 / 1.638 | 0.4307 / 0.2228 | 0.187 / 0.380 / 2.03 | ref |
| `E43-Ctrl-SingleVidCI` (ref) | 95.8% | 5.0% (13.8%) | 67.4% | 46.4% | 96.97 (— / —) | 2.053 / 1.527 | 0.2699 / 0.1533 | 0.131 / 0.312 / 2.39 | ref |
| `e45_ctrl_e34d_singlevid` | 96.80% | 4.60% (22.80%) | 72.40% | 45.20% | 163.51 (129.65 / 159.72) | 1.976 / 1.468 | 0.2681 / 0.1916 | 0.143 / 0.214 / 1.50 | PASS (attrib ctrl) |
| `e45_subspace_w4` | 97.60% | 7.20% (24.20%) | 65.60% | 48.40% | 97.36 (76.60 / 94.23) | 2.154 / 1.620 | 0.4322 / 0.2455 | 0.189 / 0.338 / 1.79 | PASS |
| `e45_subspace_bgate_w6` | 97.20% | 8.00% (28.20%) | 64.00% | 43.60% | 82.47 (68.08 / 78.34) | 2.171 / 1.621 | 0.4249 / 0.2431 | 0.199 / 0.335 / 1.69 | FAIL |

### 2.1 Subspace Breakdown (`Slot 0` vs `Slots 1..3`)

| Arm | Subspace | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank (ph)` | `eRank (trans)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `e45_ctrl_e34d_singlevid` | Slot 0 (384-D) | 95.80% | 5.60% (23.80%) | 70.60% | 45.60% | 129.65 | 101.99 |
| `e45_ctrl_e34d_singlevid` | Slots 1..3 (1152-D) | 96.60% | 5.00% (21.00%) | 72.20% | 44.20% | 159.72 | 117.79 |
| `e45_subspace_w4` | Slot 0 (384-D) | 96.00% | 11.00% (33.00%) | 59.80% | 51.00% | 76.60 | 51.07 |
| `e45_subspace_w4` | Slots 1..3 (1152-D) | 97.40% | 4.60% (17.40%) | 69.80% | 46.60% | 94.23 | 64.25 |
| `e45_subspace_bgate_w6` | Slot 0 (384-D) | 96.40% | 11.20% (41.80%) | 51.20% | 45.80% | 68.08 | 42.27 |
| `e45_subspace_bgate_w6` | Slots 1..3 (1152-D) | 97.40% | 4.40% (17.80%) | 70.40% | 42.80% | 78.34 | 48.39 |

### 2.2 Dynamic Boundary Gate Diagnostics (`e45_subspace_bgate_w6`)

- **Combination val `c_t` (`N=670`)**: mean=`0.3397` ± `0.2475`, `p10=0.0067`, `p50=0.3540`, `p90=0.6706`.
- **Goal Chain val `c_t` (`N=1,555`)**: mean=`0.2703` ± `0.2438`, `p10=0.0027`, `p50=0.2309`, `p90=0.6280`.

| Validation Split | Detector | `p80` F1 (P / R) | `ep mean+0.5std` F1 | `best` F1 (P / R, pct) | Contrast (`at - off`) |
|---|---|---:|---:|---:|---:|
| Combination val (`N=670`) | `1 - c_t` (E45 Slot-0 gate) | 72.62% (88.0/61.8) | 80.79% | 81.79% (79.8/83.9, p65) | +0.2748 |
| Combination val (`N=670`) | Single-video `1 - cos` | 70.02% (78.9/63.0) | 77.30% | 77.26% (74.0/80.8, p65) | +0.2076 |
| Goal Chain val All (`N=1,555`) | `1 - c_t` (E45 Slot-0 gate) | 71.18% (80.6/63.7) | 72.47% | 75.25% (74.0/76.5, p70) | +0.1640 |
| Goal Chain val All (`N=1,555`) | Single-video `1 - cos` | 78.34% (87.5/70.9) | 82.31% | 83.17% (81.2/85.2, p70) | +0.1978 |
| Goal Chain val 2-Step (`N=720`) | `1 - c_t` (E45 Slot-0 gate) | 67.92% (78.5/59.9) | 72.38% | 74.23% (71.0/77.8, p65) | +0.1511 |
| Goal Chain val 2-Step (`N=720`) | Single-video `1 - cos` | 77.73% (87.4/70.0) | 80.54% | 82.17% (80.4/84.0, p70) | +0.2013 |

## 3. Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)

### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp / ng / wb` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 40.20% | 40.80% | 40.50% | 1.50% | 0.00% | 533 / 57 / 5 | 0.2104 |
| `E42 WholeVid-RelReuse v1 (W=4)` | — | 45.00% | 43.00% | 44.00% | 3.50% | 0.00% | 532 / 23 / 5 | 0.1738 |
| `E42 WholeVid-RelReuse v3 (W=6)` | — | 45.80% | 43.40% | 44.60% | 0.50% | 0.00% | 504 / 45 / 5 | 0.4469 |
| `E43-Ctrl-SingleVidCI` | — | 51.20% | 49.00% | 50.10% | 0.00% | 0.00% | 430 / 64 / 5 | 0.4184 |
| `e45_ctrl_e34d_singlevid` | 0.02691 (94.64%) | 39.60% | 40.20% | 39.90% | 4.50% | 0.50% | 519 / 72 / 10 | 0.1817 |
| `e45_subspace_w4` | 0.02542 (95.06%) | 50.00% | 42.60% | 46.30% | 0.50% | 0.00% | 467 / 66 / 4 | 0.5207 |

*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.

### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever / Final` | `s1_timeout / grasp_no_sg / ng` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 64.60% | 63.20% | 63.90% | 65.60% | 0.00% | 84.10% / 82.00% | 181 / 149 / 8 | 0.1683 |
| `E42 WholeVid-RelReuse v1 (W=4)` | — | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.40% / 88.60% | 182 / 89 / 6 | 0.1828 |
| `E42 WholeVid-RelReuse v3 (W=6)` | — | 63.20% | 62.00% | 62.60% | 64.20% | 0.00% | 87.20% / 84.90% | 221 / 122 / 6 | 0.3518 |
| `E43-Ctrl-SingleVidCI` | 0.01072 (97.97%) | 67.60% | 65.60% | 66.60% | 67.00% | 0.00% | 88.60% / 86.60% | 200 / 110 / 3 | 0.4408 |
| `e45_ctrl_e34d_singlevid` | 0.01045 (98.05%) | 68.20% | 68.40% | 68.30% | 66.20% | 1.00% | 89.00% / 87.40% | 191 / 104 / 6 | 0.1428 |
| `e45_subspace_w4` | 0.01031 (98.08%) | 66.20% | 65.60% | 65.90% | 64.60% | 0.50% | 87.60% / 85.60% | 197 / 119 / 5 | 0.5562 |

### 3.3 Exact Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000` aligned `Def+Shf`, 10,000 resamples)

| Benchmark | Comparison (A vs B) | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| Combination | `e45_ctrl_e34d_singlevid vs E34-D` | 39.90% vs 40.50% | -0.60 | [-4.10, +2.90] | 157 / 163 | 0.7799 |
| Combination | `e45_ctrl_e34d_singlevid vs E42 WholeVid-RelReuse v1 (W=4)` | 39.90% vs 44.00% | -4.10 | [-7.10, -1.10] | 102 / 143 | 0.0105 |
| Combination | `e45_ctrl_e34d_singlevid vs E42 WholeVid-RelReuse v3 (W=6)` | 39.90% vs 44.60% | -4.70 | [-7.80, -1.70] | 103 / 150 | 0.0037 |
| Combination | `e45_ctrl_e34d_singlevid vs E43-Ctrl-SingleVidCI` | 39.90% vs 50.10% | -10.20 | [-13.50, -6.90] | 93 / 195 | 1.81e-09 |
| Combination | `e45_subspace_w4 vs E34-D` | 46.30% vs 40.50% | +5.80 | [+2.00, +9.50] | 209 / 151 | 0.0026 |
| Combination | `e45_subspace_w4 vs E42 WholeVid-RelReuse v1 (W=4)` | 46.30% vs 44.00% | +2.30 | [-0.90, +5.50] | 147 / 124 | 0.1813 |
| Combination | `e45_subspace_w4 vs E42 WholeVid-RelReuse v3 (W=6)` | 46.30% vs 44.60% | +1.70 | [-1.60, +4.90] | 142 / 125 | 0.3275 |
| Combination | `e45_subspace_w4 vs E43-Ctrl-SingleVidCI` | 46.30% vs 50.10% | -3.80 | [-7.20, -0.30] | 128 / 166 | 0.0308 |
| Combination | `e45_subspace_w4 vs e45_ctrl_e34d_singlevid` | 46.30% vs 39.90% | +6.40 | [+3.00, +9.70] | 177 / 113 | 0.0002 |
| Goal Chain | `e45_ctrl_e34d_singlevid vs E34-D` | 68.30% vs 63.90% | +4.40 | [+1.30, +7.40] | 149 / 105 | 0.0069 |
| Goal Chain | `e45_ctrl_e34d_singlevid vs E42 WholeVid-RelReuse v1 (W=4)` | 68.30% vs 70.30% | -2.00 | [-5.10, +0.90] | 105 / 125 | 0.2102 |
| Goal Chain | `e45_ctrl_e34d_singlevid vs E42 WholeVid-RelReuse v3 (W=6)` | 68.30% vs 62.60% | +5.70 | [+2.60, +8.80] | 159 / 102 | 0.0005 |
| Goal Chain | `e45_ctrl_e34d_singlevid vs E43-Ctrl-SingleVidCI` | 68.30% vs 66.60% | +1.70 | [-1.20, +4.70] | 121 / 104 | 0.2861 |
| Goal Chain | `e45_subspace_w4 vs E34-D` | 65.90% vs 63.90% | +2.00 | [-1.20, +5.20] | 146 / 126 | 0.2493 |
| Goal Chain | `e45_subspace_w4 vs E42 WholeVid-RelReuse v1 (W=4)` | 65.90% vs 70.30% | -4.40 | [-7.40, -1.40] | 98 / 142 | 0.0054 |
| Goal Chain | `e45_subspace_w4 vs E42 WholeVid-RelReuse v3 (W=6)` | 65.90% vs 62.60% | +3.30 | [+0.20, +6.40] | 146 / 113 | 0.0466 |
| Goal Chain | `e45_subspace_w4 vs E43-Ctrl-SingleVidCI` | 65.90% vs 66.60% | -0.70 | [-3.60, +2.30] | 109 / 116 | 0.6892 |
| Goal Chain | `e45_subspace_w4 vs e45_ctrl_e34d_singlevid` | 65.90% vs 68.30% | -2.40 | [-5.30, +0.50] | 99 / 123 | 0.1225 |

## 4. Factual Summary of Measurements

All `V-Info` and `CIRCE` within-`B` permutation tests yielded `p = 0.002` (minimum observable value at `n_perm = 500`).

1. **Subspace decoupling & hard compute gate**: Separating Slot-0 cross-episode InfoNCE from Slots 1–3 unconditional prefix orthogonality differentiated the two subspaces offline: in `e45_subspace_w4`, `Slot 0` achieved `Trans->B@1 = 11.00%` (`@5 = 33.00%`, `A_leak = 59.80%`, `Place->B@1 = 51.00%`, `eRank = 76.60`) while `Slots 1..3` expanded to `eRank = 94.23`, lifting full-`z_op` `eRank (ph)` from `61.63` (`Rel-Reuse-v2` init) to `97.36` (`Pick->A@1 = 97.60%`, passing the `eRank >= 85` and `Pick->A@1 >= 94%` gate). In `e45_subspace_bgate_w6`, the step-4,000 gate check passed (`val mean(c_t) = 0.3004`, `tau_gate = 0.07` retained), `Slot 0` reached `Trans->B@1 = 11.20%` (`@5 = 41.80%`, `A_leak = 51.20%`), and `eRank (ph)` rose to `82.47` (`Slot 0 = 68.08`, `Slots 1..3 = 78.34`), which remained below the `85.0` threshold (`82.47 < 85.0`), so downstream policy training was skipped per protocol.
2. **Boundary gate diagnostics (`e45_subspace_bgate_w6`)**: On Combination val (`N=670`), `1 - c_t` outperformed single-video cosine distance (`p80/ep/best` F1: `72.62% / 80.79% / 81.79%` vs `70.02% / 77.30% / 77.26%`). On Goal Chain 2-step val (`N=720`), `1 - c_t` scored `67.92% / 72.38% / 74.23%`, below single-video cosine distance (`77.73% / 80.54% / 82.17%`).
3. **Single-video attribution control (`e45_ctrl_e34d_singlevid`)**: Replacing `Rel-Reuse-v2` with frozen `E34-D` under the `E43-Ctrl-SingleVidCI` objective produced a benchmark split. On Combination Unseen-10, SR fell to `39.90%` (`39.60%` default / `40.20%` shifted; `-10.20 pp` vs `E43-Ctrl-SingleVidCI`, `p = 1.81e-09`; `-0.60 pp` vs `E34-D`, `p = 0.7799`), showing that `E43-Ctrl-SingleVidCI`'s Combination gain required `Rel-Reuse-v2`'s 16-frame cross-demo pretraining. On Goal Chain, however, `e45_ctrl_e34d_singlevid` reached `68.30%` (`+4.40 pp` vs `E34-D`, `p = 0.0069`; `+5.70 pp` vs `E42 v3`, `p = 0.0005`), coinciding with high effective rank (`163.51`), low `CIRCE` (`0.2681 / 0.1916`), and low `Reader` peaking (`mean_max_w = 0.1428`).
4. **Subspace-decoupled `e45_subspace_w4` (`W=4, H=3`) closed-loop results**: On Combination, it reached `46.30%` (`50.00%` default / `42.60%` shifted, `wp = 467, ng = 66, mean_max_w = 0.5207`), exceeding `E34-D` (`+5.80 pp`, `p = 0.0026`), numerically above `E42 v1` (`+2.30 pp`, `p = 0.1813`) and `E42 v3` (`+1.70 pp`, `p = 0.3275`), and below `E43-Ctrl-SingleVidCI` (`-3.80 pp`, `p = 0.0308`) due to the `default` vs `shifted` gap (`50.00%` vs `42.60%`). On Goal Chain, it scored `65.90%` (`Step1 Ever = 87.60%`, `s1_timeout = 197, mean_max_w = 0.5562`), exceeding `E42 v3` (`+3.30 pp`, `p = 0.0466`), matching `E43-Ctrl-SingleVidCI` (`-0.70 pp`, `p = 0.6892`), and remaining below `E42 v1` (`-4.40 pp`, `p = 0.0054`). Unlike `E43-Ctrl-SingleVidCI` (`CIRCE = 0.2699 / 0.1533`), restricting `L_prefix_detail` to `Slots 1..3` while keeping cross-demo losses active did not reduce full-`z_op` `CIRCE` (`0.4322 / 0.2455`) and raised `Reader` `mean_max_w` to `0.5207` (Combination) / `0.5562` (Goal Chain).

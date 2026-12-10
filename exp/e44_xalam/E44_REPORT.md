# E44 Report — Cross-Demo Algebraic Operators with TC-SIGReg (`e44_xalam`)

- **Directory**: `/data4/buaahuangxiangyun/project/icl/exp/e44_xalam` (isolated from git-tracked `exp/e44` Dynamic Boundary Gating)
- **Summary JSON**: [e44_summary.json](file:///data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/e44_summary.json)
- **Protocol**: Single seed (`seed=42`), frozen `E34-D` local 16-frame encoder (`z_ctx` untouched), reused 3-dataset CLIP caches (`21,885` train episodes, 0 actions), unmodified downstream `156.1M X_Res_Vis`, strict 5% `S5` (`369` Combination / `700` Goal Chain), `stride=16`, evaluated via `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`).

## 1. Architecture & Pretraining Summary (16K Steps, BF16 + FP32 Loss)

- **Parameter counts**: `S_theta` = `1,479,040`, `E_theta` = `8,281,986` (exported `S_theta + E_theta` = `9,761,026`, `9.76M`, matching E42 `T_traj` `9.71M`); pretraining-only `G_psi` = `1,771,264` (`W_g` zero-bias, exact `G_psi(s_a, 0) = 0`).

| Arm | Step-1K `std(e_unit)` | `lambda_sig` | Final `L_self` | Final `err_pos` / `err_neg` (`DD`) | Final `rRev` / `rAdd` | Final `std(e)` / `std(r)` |
|---|---:|---:|---:|---:|---:|---:|
| `e44_alam_single` | 1.0430 | 0.0200 (kept) | 0.0092 | — | 0.053 / 0.059 | 1.028 / 1.060 |
| `e44_xalam_cross` | 1.0607 | 0.0200 (kept) | 0.0119 | 0.0447 / 1.1740 (26.44) | 0.069 / 0.077 | 1.018 / 1.897 |

## 2. Offline Algebraic Gate & E43 Leakage Audit

### 2.1 Validation Algebraic Gate & Effective Rank

| Arm | Val Split | RelRev | RelAdd | RelId | `err_self` | `err_pos` | `err_neg` | `DD = neg/pos` | `std(r)` / `std(e)` | `eRank(s_m / e_m / z_op)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e44_alam_single` | Combo val (670) | 0.0221 | 0.0232 | 0.0142 | 0.00137 | 0.32799 | 4.63129 | 14.120 | 1.110 / 1.032 | 15.6 / 24.9 / 31.1 |
| `e44_alam_single` | Chain val (1,555) | 0.0221 | 0.0229 | 0.0143 | 0.00176 | 0.36693 | 6.75347 | 18.405 | 1.238 / 1.167 | 15.5 / 24.7 / 29.8 |
| `e44_xalam_cross` | Combo val (670) | 0.0325 | 0.0450 | 0.0198 | 0.00802 | 0.02669 | 1.42335 | 53.322 | 2.125 / 0.974 | 5.9 / 28.2 / 10.8 |
| `e44_xalam_cross` | Chain val (1,555) | 0.0328 | 0.0430 | 0.0197 | 0.00912 | 0.02519 | 1.33665 | 53.068 | 2.080 / 1.062 | 5.4 / 27.7 / 11.2 |

### 2.2 E43 External Leakage Audit on Combination (`N=615` multi-`A` val, `n_perm=500`)

| Model | Pick->A @1 | Trans->B @1 (@5) | Trans `A_leak` | Place->B @1 | `eRank` (ph) | `V-Info` T / P (bits) | `CIRCE` T / P (nHSIC) | `CKA` (within / sameB / ratio) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` (ref) | 96.6% | 2.4% (13.4%) | 79.0% | 43.8% | 100.4 | 2.102 / 1.550 | 0.3605 / 0.2358 | 0.193 / 0.279 / 1.44 |
| `E42 WholeVid-RelReuse v1` (ref) | 97.8% | 6.6% (28.0%) | 69.4% | 45.4% | 144.1 | 2.140 / 1.609 | 0.4172 / 0.2521 | 0.212 / 0.299 / 1.41 |
| `E42 WholeVid-RelReuse v3` (ref) | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.9 | 2.155 / 1.638 | 0.4307 / 0.2228 | 0.187 / 0.380 / 2.03 |
| `E43-Ctrl-SingleVidCI` (ref) | 95.8% | 5.0% (13.8%) | 67.4% | 46.4% | 97.0 | 2.053 / 1.527 | 0.2699 / 0.1533 | 0.131 / 0.312 / 2.39 |
| `e44_alam_single` | 90.6% | 12.0% (24.8%) | 55.4% | 42.4% | 28.7 | 1.674 / 1.234 | 0.1593 / 0.1025 | 0.097 / 0.148 / 1.53 |
| `e44_xalam_cross` | 85.8% | 11.0% (30.0%) | 51.0% | 37.0% | 23.4 | 2.004 / 1.436 | 0.2485 / 0.1399 | 0.126 / 0.258 / 2.04 |

## 3. Closed-Loop `S5` Evaluation (`156.1M X_Res_Vis`, `seed=42`)

### 3.1 LIBERO Spatial Combination Unseen-10 (`5% S5 = 369` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF (200) | No-Demo (200) | `wp` / `ng` / `wb` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 40.20% | 40.80% | 40.50% | 1.50% | 0.00% | 533 / 57 / 5 | 0.2104 |
| `E42 WholeVid-RelReuse v1` | — | 45.00% | 43.00% | 44.00% | 3.50% | 0.00% | 532 / 23 / 5 | 0.1738 |
| `E42 WholeVid-RelReuse v3` | — | 45.80% | 43.40% | 44.60% | 0.50% | 0.00% | 504 / 45 / 5 | 0.4469 |
| `E43-Ctrl-SingleVidCI` | — | 51.20% | 49.00% | 50.10% | 0.00% | 0.00% | 430 / 64 / 5 | 0.4184 |
| `e44_alam_single` | 0.02826 (94.51%) | 27.00% | 23.60% | 25.30% | 2.50% | 0.00% | 669 / 61 / 17 | 0.6474 |
| `e44_xalam_cross` | 0.02804 (94.57%) | 20.60% | 15.80% | 18.20% | 3.00% | 0.50% | 686 / 122 / 10 | 0.5172 |

*Failure codes*: `wp = grasped_wrong_place_or_drop`, `ng = never_grasped_approach_fail`, `wb = wrong_bowl_grasped`.

### 3.2 LIBERO Goal Chain Long-Horizon (`5% S5 = 700` eps, `N=1,000` `Def+Shf`)

| Model | Val MSE10 (`grip`) | Default (500) | Shifted (500) | Def+Shf Mean | CF DFR (500) | No-Demo (200) | `Step1 Ever` / `Final` | `s1_timeout` / `grasp_no_sg` / `ng` (/1000) | `mean_max_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | — | 64.60% | 63.20% | 63.90% | 65.60% | 0.00% | 84.1% / 82.0% | 181 / 149 / 8 | 0.1683 |
| `E42 WholeVid-RelReuse v1` | — | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.4% / 88.6% | 182 / 89 / 6 | 0.1828 |
| `E42 WholeVid-RelReuse v3` | — | 63.20% | 62.00% | 62.60% | 64.20% | 0.00% | 87.2% / 84.9% | 221 / 122 / 6 | 0.3518 |
| `E43-Ctrl-SingleVidCI` | 0.01072 (97.97%) | 67.60% | 65.60% | 66.60% | 67.00% | 0.00% | 88.6% / 86.6% | 200 / 110 / 3 | 0.4408 |
| `e44_alam_single` | 0.01107 (97.91%) | 50.40% | 50.40% | 50.40% | 50.60% | 0.50% | 76.4% / 73.8% | 233 / 216 / 8 | 0.7138 |
| `e44_xalam_cross` | 0.01073 (98.02%) | 36.00% | 37.60% | 36.80% | 39.60% | 1.50% | 63.3% / 61.2% | 244 / 348 / 6 | 0.6918 |

### 3.3 Exact Paired Two-Sided McNemar Tests & 95% Bootstrap CIs (`N=1,000` aligned `Def+Shf`)

| Benchmark | Comparison (A vs B) | SR A vs B | Diff (pp) | 95% CI (pp) | `n10 / n01` | Exact McNemar `p` |
|---|---|---:|---:|---:|---:|---:|
| Combination | `e44_alam_single` vs `E34-D` | 25.30% vs 40.50% | -15.20 | [-18.90, -11.50] | 105 / 257 | 7.79e-16 |
| Combination | `e44_alam_single` vs `E42 WholeVid-RelReuse v1` | 25.30% vs 44.00% | -18.70 | [-22.20, -15.30] | 79 / 266 | 8.34e-25 |
| Combination | `e44_alam_single` vs `E42 WholeVid-RelReuse v3` | 25.30% vs 44.60% | -19.30 | [-22.80, -15.90] | 75 / 268 | 1.38e-26 |
| Combination | `e44_alam_single` vs `E43-Ctrl-SingleVidCI` | 25.30% vs 50.10% | -24.80 | [-28.50, -21.20] | 74 / 322 | 5.63e-38 |
| Combination | `e44_xalam_cross` vs `E34-D` | 18.20% vs 40.50% | -22.30 | [-26.00, -18.50] | 92 / 315 | 1.18e-29 |
| Combination | `e44_xalam_cross` vs `E42 WholeVid-RelReuse v1` | 18.20% vs 44.00% | -25.80 | [-29.40, -22.10] | 73 / 331 | 2.49e-40 |
| Combination | `e44_xalam_cross` vs `E42 WholeVid-RelReuse v3` | 18.20% vs 44.60% | -26.40 | [-30.10, -22.60] | 85 / 349 | 4.80e-39 |
| Combination | `e44_xalam_cross` vs `E43-Ctrl-SingleVidCI` | 18.20% vs 50.10% | -31.90 | [-35.60, -28.30] | 63 / 382 | 9.28e-57 |
| Combination | `e44_xalam_cross` vs `e44_alam_single` | 18.20% vs 25.30% | -7.10 | [-10.30, -3.80] | 108 / 179 | 3.30e-05 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E34-D` | 50.10% vs 40.50% | +9.60 | [+5.90, +13.30] | 226 / 130 | 4.10e-07 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v1` | 50.10% vs 44.00% | +6.10 | [+2.90, +9.30] | 167 / 106 | 0.0003 |
| Combination | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v3` | 50.10% vs 44.60% | +5.50 | [+2.20, +8.70] | 170 / 115 | 0.0013 |
| Goal Chain | `e44_alam_single` vs `E34-D` | 50.40% vs 63.90% | -13.50 | [-16.90, -10.20] | 95 / 230 | 4.58e-14 |
| Goal Chain | `e44_alam_single` vs `E42 WholeVid-RelReuse v1` | 50.40% vs 70.30% | -19.90 | [-23.20, -16.60] | 68 / 267 | 5.21e-29 |
| Goal Chain | `e44_alam_single` vs `E42 WholeVid-RelReuse v3` | 50.40% vs 62.60% | -12.20 | [-15.70, -8.70] | 107 / 229 | 2.48e-11 |
| Goal Chain | `e44_alam_single` vs `E43-Ctrl-SingleVidCI` | 50.40% vs 66.60% | -16.20 | [-19.70, -12.60] | 90 / 252 | 6.75e-19 |
| Goal Chain | `e44_xalam_cross` vs `E34-D` | 36.80% vs 63.90% | -27.10 | [-30.90, -23.30] | 89 / 360 | 1.07e-39 |
| Goal Chain | `e44_xalam_cross` vs `E42 WholeVid-RelReuse v1` | 36.80% vs 70.30% | -33.50 | [-37.30, -29.70] | 73 / 408 | 1.72e-57 |
| Goal Chain | `e44_xalam_cross` vs `E42 WholeVid-RelReuse v3` | 36.80% vs 62.60% | -25.80 | [-29.60, -22.00] | 86 / 344 | 1.29e-37 |
| Goal Chain | `e44_xalam_cross` vs `E43-Ctrl-SingleVidCI` | 36.80% vs 66.60% | -29.80 | [-33.40, -26.10] | 69 / 367 | 3.66e-50 |
| Goal Chain | `e44_xalam_cross` vs `e44_alam_single` | 36.80% vs 50.40% | -13.60 | [-17.20, -10.00] | 112 / 248 | 5.96e-13 |
| Goal Chain | `E43-Ctrl-SingleVidCI` vs `E34-D` | 66.60% vs 63.90% | +2.70 | [-0.40, +5.80] | 138 / 111 | 0.0992 |
| Goal Chain | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v1` | 66.60% vs 70.30% | -3.70 | [-6.80, -0.50] | 105 / 142 | 0.0218 |
| Goal Chain | `E43-Ctrl-SingleVidCI` vs `E42 WholeVid-RelReuse v3` | 66.60% vs 62.60% | +4.00 | [+0.90, +7.00] | 140 / 100 | 0.0117 |


## 4. Factual Summary of Measurements

1. **Algebraic gate and TC-SIGReg stability**: Both arms met the Step-1,000 unit-scale check (`std(e_unit) = 1.043` / `1.061`, `lambda_sig = 0.02` kept unchanged) and achieved low validation algebraic errors (`RelRev = 0.022–0.033`, `RelAdd = 0.023–0.045`, `RelId = 0.014–0.020`). Cross-demo operator borrowing in Arm 2 (`e44_xalam_cross`) reduced validation cross-episode transport error `err_pos` from `0.328` to `0.027` (Combo) and `0.367` to `0.025` (Chain), raising demonstration dependence `DD = err_neg / err_pos` from `14.1–18.4` to `53.1–53.3`.
2. **Leakage vs. effective rank trade-off**: Both XALAM arms lowered E43 CIRCE (`0.159/0.103` for Arm 1, `0.249/0.140` for Arm 2 vs. `0.361/0.236` for `E34-D` and `0.270/0.153` for `E43-Ctrl-SingleVidCI`), but replacing frozen `z_op` without a residual anchor compressed effective rank substantially (`eRank_ph = 28.7` / `23.4`, `eRank(s_m) = 15.6` / `5.9` vs. `100.4` for `E34-D` and `97.0` for `E43-Ctrl-SingleVidCI`).
3. **Downstream closed-loop `S5` performance**: Despite passing the offline algebraic gate and lowering CIRCE, both XALAM arms underperformed all reference baselines on both benchmarks (`e44_alam_single`: `25.30%` Combination / `50.40%` Goal Chain; `e44_xalam_cross`: `18.20%` Combination / `36.80%` Goal Chain, all paired McNemar `p < 1e-10`). Arm 2 underperformed Arm 1 on both benchmarks (`-7.10 pp`, `p = 3.30e-5` on Combination; `-13.60 pp`, `p = 5.96e-13` on Goal Chain), coinciding with its stronger `s_m` rank compression (`eRank(s_m) = 5.9` vs. `15.6`) and higher `grasp_no_sg` (`348` vs. `216`) / `ng` (`122` vs. `61`).
4. **Completed `E43-Ctrl-SingleVidCI` Goal Chain reference**: On Goal Chain (`S5=700`), `E43-Ctrl-SingleVidCI` reached `66.60%` (`67.60%` default / `65.60%` shifted, `CF DFR = 67.00%`, `no_demo = 0.00%`), exceeding `E42 WholeVid-RelReuse v3` (`+4.00 pp`, `p = 0.0117`), showing a non-significant `+2.70 pp` difference vs. `E34-D` (`p = 0.0992`), and remaining below `E42 WholeVid-RelReuse v1` (`-3.70 pp`, `p = 0.0218`).


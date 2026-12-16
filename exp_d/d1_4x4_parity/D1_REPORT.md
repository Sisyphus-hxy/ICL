# D1 Report: Stage 0 Interface Fix (`d0_2_fix_qknorm`) & 44.7M Time-Reversal Parity Pretraining

## 1. Protocol & Architecture Summary
- **Global Protocol**: Single seed (`seed=42`), strict `W=0` (independent 16-frame chunks at stride-4 from `caches/dinov2_reg_b14_s4_p4x4_liberogen`), 5% `S5` splits (Combination `369` eps / `20K` steps; Goal Chain `700` eps / `32,178` steps), `K=8` same-task donor pool, pure diffusion loss `L_diff` (no `L_align`), and unmodified official MuJoCo evaluation harnesses (`e30.eval_combination_cl` `seed_base=2000`; `e21.eval_closed_loop` `seed_base=1000`, `N=1,000` `default + shifted`, plus `counterfactual` and `no_demo`).
- **Stage 0 Locked Downstream Interface (`d0_2_fix_qknorm`, `44.68M` E2E / `37.58M` downstream trainable)**: Retains `demo_in_norm (LayerNorm)` with learnable output scale `alpha_m` (init `0.1`), applies per-head `QK-RMSNorm (head_dim=48, weight init 1.0)` in all 4 `ReferenceReader` cross-attention layers, and unbinds query-side `(frame, cam, 4x4)` positional embeddings from `AnchorPromptPooler4x4`.
- **Stage 1 Unlabeled Pretraining (`exp_d/d1_4x4_parity`)**: `16,000` steps (`B=256` trajectories x adjacent `(m, m+1)` = `N=512` chunks/step, `BF16` forward + `FP32` loss, `dropout=0.0`) on 100% unlabeled LIBERO-Gen train videos (`combination` train `6,090` + `chain` train `13,995` = `20,085` videos, zero actions, zero task labels). Auxiliary heads (`G_psi`, `H_omega`, and Arm 2's disposable `g_phi`) are discarded prior to frozen `(4, 768)` cache export.

## 2. Stage 0 Health Gate (`d0_2_fix_qknorm`)
- **Decision**: `PASS_RUN_CHAIN_SCRATCH` (`gate_passed=True`, Goal Chain Scratch rerun: `True`).
- **Interface Health**: Closed-loop `Sink` dropped from `0.9920` (`D0_2` orig) to **`0.054`** (Val `Sink=0.057`, gate `<= 0.55`); Val `Wrong/Cross = 1.581x` (gate `>= 1.35x`); `Best Val Cross MSE10 = 0.02702`.
- **Combination Closed-Loop (`N=1,000`)**: Pooled SR = **`38.5%`** (default `38.2%`, shifted `38.8%`, CF `1.5%`, no_demo `0.0%`), delta vs `D0_2` orig (`31.2%`) = `+7.30 pp` (paired McNemar `p = 4.90e-05`).

## 3. Stage 1 Offline Encoder Gate (`16K` `.eval()`) & Zero-Shot Combination X-Ray
| Arm | Parity Err (`<1e-4`) | Static Err | `eval_std(z_ctx)` (`>=0.80`) | `eval_std(z_op)` (`>=0.80`) | `eRank_cov(z_op)` (`>=60`) | `eRank_svd(z_op)` | `eRank_cov(z_ctx)` | Wall Time | Peak VRAM | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Arm 1 (`single`) | `0.00e+00` | `0.00e+00` | 1.0158 | 0.9617 | 194.50 | 372.78 | 238.11 | 5.5m | 51.69 GiB | PASS |
| Arm 2 (`cross`) | `0.00e+00` | `0.00e+00` | 1.0126 | 0.9478 | 154.65 | 288.71 | 202.71 | 7.6m | 51.77 GiB | PASS |

### Combination Zero-Shot X-Ray (`test -> val` Unseen-10 & `val -> val` LOO)
| Arm | Feature | Split | `Pick->A @1` ↑ | `Trans->B @1` ↑ | `Trans->B @5` ↑ | `Trans A_leak` ↓ | `Place->B @1` ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Arm 1 (`single`) | `z_ctx` | test->val | 99.4% | 0.4% | 1.8% | 70.8% | 32.6% |
| Arm 1 (`single`) | `z_op` | test->val | 98.4% | 0.8% | 4.2% | 77.6% | 23.8% |
| Arm 1 (`single`) | `z_ctx` | val LOO | 99.2% | 21.0% | 62.4% | 89.7% | 42.7% |
| Arm 1 (`single`) | `z_op` | val LOO | 99.1% | 23.0% | 61.8% | 90.9% | 35.1% |
| Arm 2 (`cross`) | `z_ctx` | test->val | 99.2% | 0.2% | 2.2% | 73.0% | 32.2% |
| Arm 2 (`cross`) | `z_op` | test->val | 98.8% | 0.4% | 3.8% | 79.0% | 23.4% |
| Arm 2 (`cross`) | `q_m` | test->val | 97.8% | 1.0% | 4.2% | 78.8% | 25.8% |
| Arm 2 (`cross`) | `z_ctx` | val LOO | 99.2% | 24.5% | 66.9% | 91.2% | 44.0% |
| Arm 2 (`cross`) | `z_op` | val LOO | 99.5% | 26.0% | 63.3% | 91.9% | 37.5% |
| Arm 2 (`cross`) | `q_m` | val LOO | 99.2% | 25.8% | 61.6% | 90.9% | 37.3% |

### Arm 2 Cross-Demo Reuse Diagnostics (`u_mean`, `u > 0.05`, `DD = mean(err_neg) / mean(err_cross)`)
- **Held-out Combination Val (`16K .eval()`)**: `u_mean = 0.7592`, `u > 0.05 = 94.8%`, `DD = 6.1205` (`err_cross = 0.06629`, `err_neg = 0.40570`, `err_null = 0.48822`).
- **Training Final Window (`steps 15.5K–16K`)**: `u_mean = 0.7861`, `u > 0.05 = 94.0%`, `DD = 7.17942` (`err_cross = 0.0571`, `err_neg = 0.40848`, `neg_valid = 100.0%`).

## 4. Downstream 5% S5 Offline Validation Gate (`Val Sink <= 0.55`, `Wrong/Cross >= 1.25x`)
| Benchmark | Method | Trainable Params | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink | Wall Time | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| combination | **D1 Arm 2 (`cross`)** | 37.58M (+7.40M frz) | 18000 | 0.02639 | 1.743x | 3.291x | 94.71% | 0.2023 | 0.0105 | 25.2m | 5.73 GiB |
| combination | **D1 Arm 1 (`single`)** | 37.58M (+7.40M frz) | 18000 | 0.02816 | 1.642x | 3.295x | 94.3% | 0.1839 | 0.0135 | 34.3m | 5.54 GiB |
| combination | Stage 0 `d0_2_fix_qknorm` | 44.68M | 18000 | 0.02702 | 1.581x | 3.474x | 94.48% | 0.3027 | 0.057 | 44.1m | 17.07 GiB |
| combination | D0_2 Slim 4x4 Orig | 44.67M | 18000 | 0.02789 | 1.601x | 2.201x | 94.29% | 0.2945 | 0.9863 | 24.7m | 17.07 GiB |
| combination | CLIP BPP_Scratch (E31) | 154.34M | 20000 | 0.03049 | 1.259x | 2.07x | 94.06% | 0.202 | - | 24.8m | - |
| chain | **D1 Arm 2 (`cross`)** | 37.58M (+7.40M frz) | 26810 | 0.02074 | 1.37x | 2.298x | 96.04% | 0.1627 | 0.0179 | 38.8m | 10.0 GiB |
| chain | **D1 Arm 1 (`single`)** | 37.58M (+7.40M frz) | 26810 | 0.02162 | 1.325x | 2.062x | 95.84% | 0.142 | 0.0168 | 40.4m | 10.0 GiB |
| chain | Stage 0 `d0_2_fix_qknorm` | 44.68M | 26810 | 0.01982 | 1.292x | 2.716x | 96.12% | 0.1811 | 0.3272 | 82.4m | 27.6 GiB |
| chain | D0_2 Slim 4x4 Orig | 44.67M | 29491 | 0.02099 | 1.279x | 2.094x | 95.89% | 0.2 | 0.7758 | 80.0m | 27.6 GiB |
| chain | CLIP BPP_Scratch (E22) | 154.34M | 24129 | 0.01245 | 1.255x | 1.452x | 97.75% | 0.2444 | - | 41.3m | - |

## 5. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`, `N=1,000`)
| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D1 Arm 2 (d1_4x4_parity_cross, 44.7M)** | 37.6% | 37.8% | **37.7%** | 1.0% | 0.0% | 0.194 | 0.0124 | 9 | 519 | 95 |
| **D1 Arm 1 (d1_4x4_parity_single, 44.7M)** | 31.4% | 33.0% | **32.2%** | 1.0% | 0.0% | 0.1676 | 0.0159 | 13 | 570 | 95 |
| **Stage 0 d0_2_fix_qknorm Scratch (44.7M)** | 38.2% | 38.8% | **38.5%** | 1.5% | 0.0% | 0.2558 | 0.054 | 4 | 544 | 67 |
| D0_2 Slim 4x4 Scratch Orig (44.7M) | 32.8% | 29.6% | **31.2%** | 2.5% | 0.0% | 0.2852 | 0.992 | 25 | 552 | 111 |
| D0_1 Full 4x4 Scratch (152.3M) | 47.4% | 50.6% | **49.0%** | 0.5% | - | 0.3358 | 0.3598 | 17 | 453 | 40 |
| CLIP BPP_Scratch (E31, 154.3M) | 27.0% | 26.2% | **26.6%** | 4.5% | 0.5% | 0.1939 | - | 41 | 576 | 117 |
| E34-D (CLIP Pretrained, 156.1M) | 40.2% | 40.8% | **40.5%** | 1.5% | 0.0% | 0.2104 | - | 5 | 533 | 57 |
| CLIP E42 Rel-Reuse-v2 16f (156.1M) | 43.6% | 45.6% | **44.6%** | 1.5% | 0.0% | 0.4831 | - | 1 | 497 | 56 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, `N=1,000` `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 Arm 2 (cross) vs D1 Arm 1 (single) | 37.70% | 32.20% | +5.50 | [+2.30, +8.70] | 165 / 110 | 0.0011 | +6.20 | +4.80 |
| D1 Arm 2 (cross) vs Stage 0 d0_2_fix_qknorm Scratch (44.7M) | 37.70% | 38.50% | -0.80 | [-4.10, +2.50] | 139 / 147 | 0.6790 | -0.60 | -1.00 |
| D1 Arm 1 (single) vs Stage 0 d0_2_fix_qknorm Scratch (44.7M) | 32.20% | 38.50% | -6.30 | [-9.80, -2.80] | 133 / 196 | 0.0006 | -6.80 | -5.80 |
| D1 Arm 2 (cross) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 37.70% | 31.20% | +6.50 | [+2.80, +10.10] | 209 / 144 | 0.0006 | +4.80 | +8.20 |
| D1 Arm 1 (single) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 32.20% | 31.20% | +1.00 | [-2.80, +4.70] | 182 / 172 | 0.6325 | -1.40 | +3.40 |
| Stage 0 d0_2_fix_qknorm Scratch (44.7M) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 38.50% | 31.20% | +7.30 | [+3.90, +10.70] | 195 / 122 | 4.90e-05 | +5.40 | +9.20 |
| D1 Arm 2 (cross) vs CLIP E42 Rel-Reuse-v2 16f (156.1M) | 37.70% | 44.60% | -6.90 | [-10.80, -2.90] | 168 / 237 | 0.0007 | -6.00 | -7.80 |
| D1 Arm 1 (single) vs CLIP E42 Rel-Reuse-v2 16f (156.1M) | 32.20% | 44.60% | -12.40 | [-16.50, -8.40] | 156 / 280 | 3.03e-09 | -12.20 | -12.60 |

### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `combination`
| Unseen Test Task | **D1 Arm 2 (`cross`)** | **D1 Arm 1 (`single`)** | Stage 0 Scratch | D0_2 Orig | CLIP E42 (156.1M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | **28.0%** | **13.0%** | 44.0% | 14.0% | 43.0% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | **30.0%** | **34.0%** | 24.0% | 53.0% | 34.0% |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | **0.0%** | **4.0%** | 1.0% | 0.0% | 49.0% |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | **76.0%** | **53.0%** | 58.0% | 19.0% | 35.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | **26.0%** | **16.0%** | 23.0% | 27.0% | 7.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | **89.0%** | **73.0%** | 84.0% | 51.0% | 69.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | **7.0%** | **24.0%** | 10.0% | 6.0% | 10.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | **36.0%** | **36.0%** | 35.0% | 11.0% | 52.0% |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | **30.0%** | **19.0%** | 31.0% | 63.0% | 64.0% |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | **55.0%** | **50.0%** | 75.0% | 68.0% | 83.0% |

## 6. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`, `N=1,000`)
| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D1 Arm 2 (d1_4x4_parity_cross, 44.7M)** | 38.6% | 38.8% | **38.7%** | 39.2% | 0.0% | 0.0% | 0.1342 | 0.0139 | 292 | 30 | 1 | 272 | 18 |
| **D1 Arm 1 (d1_4x4_parity_single, 44.7M)** | 48.4% | 44.8% | **46.6%** | 45.4% | 0.2% | 0.0% | 0.116 | 0.0142 | 315 | 16 | 0 | 193 | 10 |
| **Stage 0 d0_2_fix_qknorm Scratch (44.7M)** | 42.2% | 45.8% | **44.0%** | 40.4% | 0.0% | 0.0% | 0.1437 | 0.3388 | 302 | 23 | 1 | 228 | 6 |
| D0_2 Slim 4x4 Scratch Orig (44.7M) | 52.4% | 53.0% | **52.7%** | 51.2% | 0.0% | 0.0% | 0.1803 | 0.7791 | 280 | 24 | 0 | 162 | 7 |
| CLIP BPP_Scratch (E22, 154.3M) | 33.0% | 33.6% | **33.3%** | 36.0% | 0.8% | 0.0% | 0.129 | - | 218 | 7 | 12 | 422 | 8 |
| D0 Arm 1 Slim Patch Scratch (49.0M) | 41.8% | 37.0% | **39.4%** | 37.8% | 0.4% | 0.0% | 0.2184 | 0.021 | 292 | 37 | 1 | 263 | 13 |
| E34-D (CLIP Pretrained, 156.1M) | 64.6% | 63.2% | **63.9%** | 65.6% | 0.0% | 0.0% | 0.1683 | - | 181 | 21 | 2 | 149 | 8 |
| CLIP E42 Rel-Reuse-v2 16f (156.1M) | 64.6% | 64.6% | **64.6%** | 59.4% | 0.4% | 0.5% | 0.5401 | - | 218 | 20 | 1 | 104 | 11 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, `N=1,000` `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ | CF DFR Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 Arm 2 (cross) vs D1 Arm 1 (single) | 38.70% | 46.60% | -7.90 | [-11.40, -4.40] | 122 / 201 | 1.30e-05 | -9.80 | -6.00 | -6.20 |
| D1 Arm 2 (cross) vs Stage 0 d0_2_fix_qknorm Scratch (44.7M) | 38.70% | 44.00% | -5.30 | [-8.90, -1.70] | 142 / 195 | 0.0045 | -3.60 | -7.00 | -1.20 |
| D1 Arm 1 (single) vs Stage 0 d0_2_fix_qknorm Scratch (44.7M) | 46.60% | 44.00% | +2.60 | [-1.10, +6.30] | 189 / 163 | 0.1826 | +6.20 | -1.00 | +5.00 |
| D1 Arm 2 (cross) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 38.70% | 52.70% | -14.00 | [-17.50, -10.50] | 97 / 237 | 1.15e-14 | -13.80 | -14.20 | -12.00 |
| D1 Arm 1 (single) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 46.60% | 52.70% | -6.10 | [-9.60, -2.50] | 131 / 192 | 0.0008 | -4.00 | -8.20 | -5.80 |
| Stage 0 d0_2_fix_qknorm Scratch (44.7M) vs D0_2 Slim 4x4 Scratch Orig (44.7M) | 44.00% | 52.70% | -8.70 | [-12.30, -5.10] | 123 / 210 | 2.15e-06 | -10.20 | -7.20 | -10.80 |
| D1 Arm 2 (cross) vs CLIP E42 Rel-Reuse-v2 16f (156.1M) | 38.70% | 64.60% | -25.90 | [-29.40, -22.30] | 68 / 327 | 1.02e-41 | -26.00 | -25.80 | -20.20 |
| D1 Arm 1 (single) vs CLIP E42 Rel-Reuse-v2 16f (156.1M) | 46.60% | 64.60% | -18.00 | [-21.70, -14.30] | 100 / 280 | 7.57e-21 | -16.20 | -19.80 | -14.00 |

### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `chain`
| Unseen Test Task | **D1 Arm 2 (`cross`)** | **D1 Arm 1 (`single`)** | Stage 0 Scratch | D0_2 Orig | CLIP E42 (156.1M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove` | **52.0%** | **48.0%** | 53.0% | 57.0% | 68.0% |
| `open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet` | **60.0%** | **84.0%** | 51.0% | 96.0% | 71.0% |
| `push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate` | **0.0%** | **0.0%** | 0.0% | 0.0% | 47.0% |
| `put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl` | **0.0%** | **2.0%** | 0.0% | 0.0% | 0.0% |
| `put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate` | **60.0%** | **46.0%** | 65.0% | 86.0% | 92.0% |
| `put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese` | **20.0%** | **41.0%** | 41.0% | 67.0% | 53.0% |
| `put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl` | **40.0%** | **30.0%** | 61.0% | 26.0% | 73.0% |
| `put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove` | **31.0%** | **48.0%** | 45.0% | 64.0% | 73.0% |
| `put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet` | **32.0%** | **81.0%** | 41.0% | 35.0% | 78.0% |
| `turn_on_the_stove_and_then_put_the_bowl_on_the_stove` | **92.0%** | **86.0%** | 83.0% | 96.0% | 91.0% |

## 7. Objective Summary
1. **Stage 0 Interface Repair**: Adding `alpha_m` (init `0.1`) + per-head `QK-RMSNorm` + unbound query positional embeddings reduced Combination closed-loop `Sink` from `0.9920` to `0.054` (`Val Sink = 0.057`, `Wrong/Cross = 1.581x`) with Combination pooled SR `38.5%` vs `D0_2` orig `31.2%`.
2. **Combination Unseen-10 (`N=1,000`)**: `D1 Arm 1 (single)` achieved `32.2%` (`CF 1.0%`, `no_demo 0.0%`, `Sink 0.0159`), and `D1 Arm 2 (cross)` achieved `37.7%` (`CF 1.0%`, `no_demo 0.0%`, `Sink 0.0124`), compared to Stage 0 Scratch `38.5%`, `D0_2` orig `31.2%`, and `156.1M CLIP E42` `44.6%`.
3. **Goal Chain (`N=1,000`)**: `D1 Arm 1 (single)` achieved `46.6%` (`CF DFR 45.4%`, `no_demo 0.0%`, `Sink 0.0142`), and `D1 Arm 2 (cross)` achieved `38.7%` (`CF DFR 39.2%`, `no_demo 0.0%`, `Sink 0.0139`), compared to Scratch anchor `44.0%` and `156.1M CLIP E42` `64.6%`.


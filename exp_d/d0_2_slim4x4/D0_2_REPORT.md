# D0_2 Report: Slim DINOv2 4x4 Spatial-Grid BPP_Scratch (~44.7M) Dual-Benchmark Baselines

## 1. Architecture & Protocol Summary
- **Workspace & Controls**: Isolated `exp_d/d0_2_slim4x4`, single seed `42`, strictly independent 16-frame chunks (`W=0`), zero unlabeled pretraining, reusing `caches/dinov2_reg_b14_s4_p4x4_liberogen` (`stride=4`).
- **Training & Evaluation Protocol**: 5% `S5` splits (`Combination`: 369 eps / 20,000 steps; `Goal Chain`: 700 eps / 32,178 steps), `K=8` cyclic same-task donor pool, benchmark-matched `ActionNormalizer`, global `bs=256`, AdamW (`lr=1.5e-4 -> 1e-5`, `warmup=500`, `EMA=0.999`, `bf16`, `dropout=0.1`, `self_ratio=0.025`), and unmodified official MuJoCo harnesses (`e30.eval_combination_cl` `seed_base=2000`; `e21.eval_closed_loop` `seed_base=1000`, `default + shifted + cf + no_demo`).
- **Feature Parity Gate (`combination`)**: **PASS** (online `F.adaptive_avg_pool2d(4x4)` vs cached shards: `mean_patch_cos=1.000000`, `mean_abs=0.00000`, `max_abs=0.00000`).
- **Feature Parity Gate (`chain`)**: **PASS** (online `F.adaptive_avg_pool2d(4x4)` vs cached shards: `mean_patch_cos=0.999942`, `mean_abs=0.00560`, `max_abs=0.06445`).

### Model Parameter Comparison (`D0_2 ~44.7M` vs `D0_1 152.3M` vs `CLIP 154.3M / 156.1M`)
| Submodule / Model | `D0_2 Slim 4x4` | `D0_1 Full 4x4` | Ratio (`D0_1 / D0_2`) |
| --- | ---: | ---: | ---: |
| Factorized `(frame, cam, 4x4, slot)` pos embeddings | 21,504 (0.02M) | 21,504 (0.02M) | 1.00x |
| `AnchorPromptPooler4x4` (`768d, latent_len=4`) | 7,087,872 (7.09M) | 7,087,872 (7.09M) | 1.00x |
| `reader_in_proj` (`LN+Linear 768->384` x2) | 593,664 (0.59M) | - | - |
| `ReferenceReader` (`4L, d=384, h=8, ffn=1536` vs `d=768`) | 9,569,280 (9.57M) | 38,012,928 (38.01M) | 3.97x |
| `SpatialVisualSkipConditioner` (`cond=1536` vs `3072`) | 56,928 (0.06M) | 149,184 (0.15M) | 2.62x |
| `ConditionalUnet1D` (`[128,256,512]` vs `[256,512,1024]`) | 27,336,458 (27.34M) | 107,035,530 (107.04M) | 3.92x |
| **Total Trainable (`D0_2` vs `D0_1`)** | **44,665,706 (44.67M)** | **152,307,018 (152.31M)** | **3.41x** |
| Reference: `CLIP BPP_Scratch` (`E31 / E22`) | - | 154,340,000 (154.34M) | 3.46x |
| Reference: `CLIP Pretrained X_Res_Vis` (`E34-D / E42`) | - | 156,100,000 (156.10M) | 3.49x |
| Reference: `D0 Arm 1` (`16x16 Perceiver Slim BPP`) | - | 49,040,330 (49.04M) | 1.10x |

## 2. Offline Validation & Training Cost (5% S5, `seed=42`)
| Benchmark | Method | Params | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Val `max_w` | Val Sink | Wall Time | Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| combination | **D0_2 Slim DINOv2-4x4-s4** | 44.67M | 18000 | 0.02789 | 1.601x | 2.201x | 94.29% | 0.2945 | 0.9863 | 24.7m | 17.07 GiB |
| combination | D0_1 DINOv2-4x4-s4 | 152.31M | 20000 | 0.0269 | 1.551x | 1.94x | 94.49% | 0.3321 | 0.3857 | 67.7m | 19.91 GiB |
| combination | D0_1 DINOv2-CLS (s1) | 154.34M | 20000 | 0.02937 | 1.481x | 2.606x | 94.15% | 0.2563 | - | 35.5m | 6.5 GiB |
| combination | CLIP BPP_Scratch (E31) | 154.34M | 20000 | 0.03049 | 1.259x | 2.07x | 94.06% | 0.202 | - | 24.8m | - |
| combination | D0 Arm 1 (16x16 s4) | 49.04M | 16000 | 0.03358 | 1.401x | 2.32x | 93.07% | 0.3383 | 0.1558 | 638.0m | 17.47 GiB |
| chain | **D0_2 Slim DINOv2-4x4-s4** | 44.67M | 29491 | 0.02099 | 1.279x | 2.094x | 95.89% | 0.2 | 0.7758 | 80.0m | 27.6 GiB |
| chain | CLIP BPP_Scratch (E22) | 154.34M | 24129 | 0.01245 | 1.255x | 1.452x | 97.75% | 0.2444 | - | 41.3m | - |
| chain | D0 Arm 1 (16x16 s4) | 49.04M | 32172 | 0.0227 | 1.245x | 2.426x | 95.63% | 0.2498 | 0.0323 | 1066.1m | 34.82 GiB |

## 3. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`)
- **Gate Check (`SR >= 44.0%`)**: `D0_2` pooled SR = **31.2%** vs `D0_1 (152.3M)` = `49.0%` (`Δ = -17.80 pp`; below 44.0% threshold — user accepted 44.67M baseline and authorized Goal Chain evaluation).

| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | No-Demo (200) | `mean_max_w` | Sink | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D0_2 Slim DINOv2-4x4-s4 Spatial BPP (44.7M, s42)** | 32.8% | 29.6% | **31.2%** | 2.5% | 0.0% | 0.2852 | 0.992 | 25 | 552 | 111 |
| D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42) | 47.4% | 50.6% | **49.0%** | 0.5% | - | 0.3358 | 0.3598 | 17 | 453 | 40 |
| D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42) | 29.2% | 33.2% | **31.2%** | 0.0% | - | 0.2429 | - | 9 | 549 | 130 |
| CLIP BPP_Scratch (E31, 154.3M, s42) | 27.0% | 26.2% | **26.6%** | 4.5% | 0.5% | 0.1939 | - | 41 | 576 | 117 |
| D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 33.2% | 25.4% | **29.3%** | 4.0% | 0.0% | 0.3147 | 0.1682 | 21 | 533 | 153 |
| E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 40.2% | 40.8% | **40.5%** | 1.5% | 0.0% | 0.2104 | - | 5 | 533 | 57 |
| E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 43.6% | 45.6% | **44.6%** | 1.5% | 0.0% | 0.4831 | - | 1 | 497 | 56 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, N=1,000 `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_2 (Slim 4x4, 44.7M) vs D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42) | 31.20% | 49.00% | -17.80 | [-21.20, -14.30] | 85 / 263 | 2.67e-22 | -14.60 | -21.00 |
| D0_2 (Slim 4x4, 44.7M) vs D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42) | 31.20% | 31.20% | +0.00 | [-3.20, +3.20] | 137 / 137 | 1.0000 | +3.60 | -3.60 |
| D0_2 (Slim 4x4, 44.7M) vs CLIP BPP_Scratch (E31, 154.3M, s42) | 31.20% | 26.60% | +4.60 | [+1.10, +8.10] | 181 / 135 | 0.0112 | +5.80 | +3.40 |
| D0_2 (Slim 4x4, 44.7M) vs D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 31.20% | 29.30% | +1.90 | [-1.60, +5.40] | 170 / 151 | 0.3151 | -0.40 | +4.20 |
| D0_2 (Slim 4x4, 44.7M) vs E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 31.20% | 40.50% | -9.30 | [-13.00, -5.50] | 143 / 236 | 2.05e-06 | -7.40 | -11.20 |
| D0_2 (Slim 4x4, 44.7M) vs E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 31.20% | 44.60% | -13.40 | [-17.20, -9.50] | 135 / 269 | 2.43e-11 | -10.80 | -16.00 |

### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `combination`
| Unseen Test Task | **D0_2 Slim 4x4 (44.7M)** | D0_1 Full 4x4 (152.3M) | Δ (`D0_2 − D0_1`) | D0_1 CLS | CLIP Scratch | D0 Arm 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | **14.0%** | 46.0% | -32.0 pp | 24.0% | 13.0% | 22.0% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | **53.0%** | 42.0% | +11.0 pp | 21.0% | 22.0% | 13.0% |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | **0.0%** | 0.0% | +0.0 pp | 3.0% | 25.0% | 13.0% |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | **19.0%** | 78.0% | -59.0 pp | 11.0% | 6.0% | 15.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | **27.0%** | 1.0% | +26.0 pp | 19.0% | 2.0% | 17.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | **51.0%** | 100.0% | -49.0 pp | 91.0% | 61.0% | 38.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | **6.0%** | 37.0% | -31.0 pp | 7.0% | 11.0% | 22.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | **11.0%** | 38.0% | -27.0 pp | 9.0% | 11.0% | 30.0% |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | **63.0%** | 64.0% | -1.0 pp | 43.0% | 47.0% | 47.0% |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | **68.0%** | 84.0% | -16.0 pp | 84.0% | 68.0% | 76.0% |

## 4. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`)
| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF DFR (500) ↑ | CF OrigSR ↓ | No-Demo (200) | `mean_max_w` | Sink | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **D0_2 Slim DINOv2-4x4-s4 Spatial BPP (44.7M, s42)** | 52.4% | 53.0% | **52.7%** | 51.2% | 0.0% | 0.0% | 0.1803 | 0.7791 | 280 | 24 | 0 | 162 | 7 |
| CLIP BPP_Scratch (E22, 154.3M, s42) | 33.0% | 33.6% | **33.3%** | 36.0% | 0.8% | 0.0% | 0.129 | - | 218 | 7 | 12 | 422 | 8 |
| D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 41.8% | 37.0% | **39.4%** | 37.8% | 0.4% | 0.0% | 0.2184 | 0.021 | 292 | 37 | 1 | 263 | 13 |
| E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 64.6% | 63.2% | **63.9%** | 65.6% | 0.0% | 0.0% | 0.1683 | - | 181 | 21 | 2 | 149 | 8 |
| E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 64.6% | 64.6% | **64.6%** | 59.4% | 0.4% | 0.5% | 0.5401 | - | 218 | 20 | 1 | 104 | 11 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, N=1,000 `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ | CF DFR Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_2 (Slim 4x4, 44.7M) vs CLIP BPP_Scratch (E22, 154.3M, s42) | 52.70% | 33.30% | +19.40 | [+15.50, +23.40] | 318 / 124 | 1.01e-20 | +19.40 | +19.40 | +15.20 |
| D0_2 (Slim 4x4, 44.7M) vs D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 52.70% | 39.40% | +13.30 | [+9.70, +16.90] | 244 / 111 | 1.35e-12 | +10.60 | +16.00 | +13.40 |
| D0_2 (Slim 4x4, 44.7M) vs E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 52.70% | 63.90% | -11.20 | [-14.80, -7.60] | 117 / 229 | 1.75e-09 | -12.20 | -10.20 | -14.40 |
| D0_2 (Slim 4x4, 44.7M) vs E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 52.70% | 64.60% | -11.90 | [-15.50, -8.30] | 113 / 232 | 1.40e-10 | -12.20 | -11.60 | -8.20 |

### Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `chain`
| Unseen Test Task | **D0_2 Slim 4x4 (44.7M)** | CLIP Scratch (E22, 154.3M) | Δ (`D0_2 − E22`) | D0 Arm 1 (49.0M) | E42 Pretrained (156.1M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove` | **57.0%** | 14.0% | +43.0 pp | 44.0% | 68.0% |
| `open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet` | **96.0%** | 50.0% | +46.0 pp | 81.0% | 71.0% |
| `push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate` | **0.0%** | 38.0% | -38.0 pp | 5.0% | 47.0% |
| `put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl` | **0.0%** | 19.0% | -19.0 pp | 1.0% | 0.0% |
| `put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate` | **86.0%** | 66.0% | +20.0 pp | 35.0% | 92.0% |
| `put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese` | **67.0%** | 34.0% | +33.0 pp | 33.0% | 53.0% |
| `put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl` | **26.0%** | 40.0% | -14.0 pp | 50.0% | 73.0% |
| `put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove` | **64.0%** | 5.0% | +59.0 pp | 41.0% | 73.0% |
| `put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet` | **35.0%** | 23.0% | +12.0 pp | 28.0% | 78.0% |
| `turn_on_the_stove_and_then_put_the_bowl_on_the_stove` | **96.0%** | 44.0% | +52.0 pp | 76.0% | 91.0% |

## 5. Objective Summary & Diagnostic Notes (Baseline Anchor for D1)
1. **Parameter & Compute Footprint**: `D0_2 Slim 4x4` uses `44,665,706` (`44.67M`) trainable parameters (`3.41x` smaller than `D0_1 152.31M`, `3.46x` smaller than `CLIP BPP_Scratch 154.34M`, `3.49x` smaller than `CLIP X_Res_Vis 156.10M`, and `9%` smaller than `D0 Arm 1 49.04M`). Training completed in `24.7 min` (Combination, 2x RTX 6000D DDP, peak VRAM `17.07 GiB`) and `80.0 min` (Goal Chain, 2x RTX A6000 DDP, peak VRAM `27.6 GiB`). Closed-loop server latency averaged `28.23 ms/req` on Combination and `27.61 ms/req` on Goal Chain.
2. **Combination Unseen-10 (`seed_base=2000`)**: `D0_2 (44.67M)` achieved `31.2%` pooled SR (`default 32.8%`, `shifted 29.6%`, `CF 2.5%`, `no_demo 0.0%`). Relative to `154.3M CLIP BPP_Scratch (E31, 26.6%)`, it is `+4.60 pp` higher (paired McNemar `p = 0.0112`); relative to `152.3M D0_1 4x4 (49.0%)`, the 3.41x parameter reduction lowers SR by `-17.80 pp` (`p = 2.67e-22`). Of the `263` trials where `D0_1` succeeded and `D0_2` failed, `95.8%` (`252/263`) were spatial/motor execution failures (`169` `wp`, `83` `ng`) while only `11` (`4.2%`) were `wb`, consistent with higher offline `pos_l2` (`0.1592` vs `0.1528`, `+4.2%`) and `rot_mse` (`+7.5%`) despite higher `Wrong/Cross` (`1.601x` vs `1.551x`). Note that `demo_in_norm (LayerNorm)` also increased `m_d` scale relative to `D0_1` (`std 1.09` vs `0.09`), yielding elevated attention sink mass (`0.992` Combination / `0.779` Chain).
3. **Goal Chain (`seed_base=1000`)**: `D0_2 (44.67M)` achieved `52.7%` pooled SR (`default 52.4%`, `shifted 53.0%`, `CF DFR 51.2%`, `CF OrigSR 0.0%`, `no_demo 0.0%`, `wt = 0/1,000`). With 3.46x fewer parameters and zero unlabeled pretraining, it outperforms `154.3M CLIP BPP_Scratch (E22, 33.3%)` by `+19.40 pp` (`p = 1.01e-20`) and `49.0M D0 Arm 1 (39.4%)` by `+13.30 pp` (`p = 1.35e-12`), while remaining below `156.1M` unlabeled-pretrained CLIP `X_Res_Vis` (`E34-D 63.9%`, `E42 64.6%`), providing a clear dual-benchmark scratch anchor (`31.2%` Combination / `52.7%` Chain) for `D1` pretraining evaluation.


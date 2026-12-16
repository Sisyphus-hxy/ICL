# D0_1 Report: Controlled Visual Feature Comparison in 5% `BPP_Scratch` (CLIP CLS vs. DINOv2 CLS vs. DINOv2 4x4 Stride-4)

## 1. Controlled Protocol & Parity Verification
- **Objective**: Isolate the effect of visual features on 5% LIBERO-Gen Spatial Combination (`S5 = 369` eps, `20,000` steps, `seed=42`, zero unlabeled pretraining) against the matched CLIP `BPP_Scratch` baseline (`exp/e31`, `154.34M`):
  1. **`D0_1 DINOv2-CLS` (`154.34M`, `stride=1`)**: Exact unmodified `E21Policy(arch_key='BPP_Scratch')`, swapping only CLIP ViT-B/16 CLS `(2, 768)` -> frozen `dinov2-with-registers-base` CLS `(2, 768)` (no patches). Bit-identical S5 split, K=8 donor pool, `ActionNormalizer`, batch RNG, and optimizer.
  2. **`D0_1 DINOv2-4x4-s4` (`152.31M`, `stride=4`)**: Reuses existing `4x4` adaptive-avg-pooled DINOv2 patches `(2, 16, 768)` at 1/4 frame sampling (`caches/dinov2_reg_b14_s4_p4x4_liberogen`). Same S5 369 eps, K=8 donor pool, `ActionNormalizer`, 20k steps (`bs=256`, 2x A6000 DDP), exact same 4L `ReferenceReader` (`38.01M`) and `107.04M` `ConditionalUnet1D`; adds factorized `(frame, cam, 4x4 spatial)` pos embeddings (`21.5K`), `AnchorPromptPooler4x4(latent_len=4)` (`7.09M`, pooling 4 stride-4 frames per 16-frame chunk), and position-preserving `SpatialVisualSkipConditioner` (`0.15M`, `64 x 24 = 1536` per stream -> `3072`).
- **DINOv2-CLS Cache & Parity Gate (`combination`)**: `369` S5 + `670` Val = `1039` eps (`185,471` frames; reused `46,762` stride-4 CLS + extracted `138,709` missing frames) | **PASS** (online vs dense `mean_cos=0.999948`, `max_abs=0.06250`; s4 shard vs dense `mean_cos=1.000000`, `max_abs=0.00000`).
- **DINOv2-4x4-s4 Parity Gate (`combination`)**: `369` S5 (`16,852` stride-4 starts) + `670` Val (`2.31 GB` GPU-resident) | **PASS** (online `F.adaptive_avg_pool2d(4x4)` vs `dinov2_reg_b14_s4_p4x4_liberogen` shards: `mean_patch_cos=0.999934`, `mean_abs=0.00602`, `max_abs=0.07031`).

## 2. Offline Validation Comparison (5% S5, Single Seed `42`)
| Benchmark | Method | Visual Features | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ | NoDemo/Cross ↑ | Val Grip Acc ↑ | Wall Time | Peak VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| combination | CLIP BPP_Scratch (E31) | CLIP ViT-B/16 CLS (768d) | 20000 | 0.03049 | 1.259x | 2.07x | 94.06% | 24.8m | - |
| combination | **D0_1 DINOv2-CLS BPP_Scratch** | **DINOv2-B/14+reg CLS (768d, s1)** | 20000 | **0.02937** | **1.481x** | **2.606x** | **94.15%** | 35.5m | 6.5 GiB |
| combination | **D0_1 DINOv2-4x4-s4 Spatial BPP** | **DINOv2-B/14+reg 4x4 avg-pool (16x768, s4)** | 20000 | **0.0269** | **1.551x** | **1.94x** | **94.49%** | 67.7m | 19.91 GiB |

## 3. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`, No `no_demo`)
| Method | Default (500) ↑ | Shifted (500) ↑ | **Pooled Mean (N=1,000) ↑** | CF (200) ↓ | `mean_max_w` | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP BPP_Scratch (E31, 154.3M, s42) | 27.0% | 26.2% | **26.6%** | 4.5% | 0.1939 | 41 | 576 | 117 |
| **D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42)** | 29.2% | 33.2% | **31.2%** | 0.0% | 0.2429 | 9 | 549 | 130 |
| **D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42)** | 47.4% | 50.6% | **49.0%** | 0.5% | 0.3358 | 17 | 453 | 40 |
| D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 33.2% | 25.4% | **29.3%** | 4.0% | 0.3147 | 21 | 533 | 153 |
| E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 40.2% | 40.8% | **40.5%** | 1.5% | 0.2104 | 5 | 533 | 57 |
| E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 43.6% | 45.6% | **44.6%** | 1.5% | 0.4831 | 1 | 497 | 56 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, N=1,000 `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10 / n01` | McNemar `p` | Default Δ | Shifted Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0_1 (DINOv2-CLS) vs CLIP BPP_Scratch (E31, 154.3M, s42) | 31.20% | 26.60% | +4.60 | [+1.40, +7.90] | 160 / 114 | 0.0065 | +2.20 | +7.00 |
| D0_1 (DINOv2-CLS) vs D0_1 DINOv2-4x4-s4 Spatial BPP (152.3M, s42) | 31.20% | 49.00% | -17.80 | [-21.20, -14.50] | 78 / 256 | 2.91e-23 | -18.20 | -17.40 |
| D0_1 (DINOv2-CLS) vs D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 31.20% | 29.30% | +1.90 | [-1.50, +5.40] | 165 / 146 | 0.3074 | -4.00 | +7.80 |
| D0_1 (DINOv2-CLS) vs E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 31.20% | 40.50% | -9.30 | [-12.80, -5.60] | 119 / 212 | 3.60e-07 | -11.00 | -7.60 |
| D0_1 (DINOv2-CLS) vs E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 31.20% | 44.60% | -13.40 | [-17.10, -9.70] | 118 / 252 | 2.73e-12 | -14.40 | -12.40 |
| D0_1 (DINOv2-4x4-s4) vs CLIP BPP_Scratch (E31, 154.3M, s42) | 49.00% | 26.60% | +22.40 | [+18.60, +26.10] | 321 / 97 | 4.33e-29 | +20.40 | +24.40 |
| D0_1 (DINOv2-4x4-s4) vs D0_1 DINOv2-CLS BPP_Scratch (154.3M, s42) | 49.00% | 31.20% | +17.80 | [+14.50, +21.20] | 256 / 78 | 2.91e-23 | +18.20 | +17.40 |
| D0_1 (DINOv2-4x4-s4) vs D0 Arm 1 DINOv2-Patch Slim BPP (49.0M, s42) | 49.00% | 29.30% | +19.70 | [+15.90, +23.50] | 304 / 107 | 5.84e-23 | +14.20 | +25.20 |
| D0_1 (DINOv2-4x4-s4) vs E34-D (CLIP Pretrained X_Res_Vis, 156.1M) | 49.00% | 40.50% | +8.50 | [+4.70, +12.30] | 234 / 149 | 1.64e-05 | +7.20 | +9.80 |
| D0_1 (DINOv2-4x4-s4) vs E42 Rel-Reuse-v2 (CLIP Pretrained 16f, 156.1M) | 49.00% | 44.60% | +4.40 | [+0.50, +8.30] | 219 / 175 | 0.0302 | +3.80 | +5.00 |

## 4. Per-Task Pooled SR (`default + shifted`, 100 trials/task) — `combination`
| Unseen Test Task | CLIP BPP_Scratch | **D0_1 DINOv2-CLS (s1)** | **D0_1 DINOv2-4x4 (s4)** | Δ (4x4 − CLS) | D0 Arm 1 (16x16 s4) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | 13.0% | **24.0%** | **46.0%** | +22.0 pp | 22.0% |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | 22.0% | **21.0%** | **42.0%** | +21.0 pp | 13.0% |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | 25.0% | **3.0%** | **0.0%** | -3.0 pp | 13.0% |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | 6.0% | **11.0%** | **78.0%** | +67.0 pp | 15.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | 2.0% | **19.0%** | **1.0%** | -18.0 pp | 17.0% |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | 61.0% | **91.0%** | **100.0%** | +9.0 pp | 38.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | 11.0% | **7.0%** | **37.0%** | +30.0 pp | 22.0% |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | 11.0% | **9.0%** | **38.0%** | +29.0 pp | 30.0% |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | 47.0% | **43.0%** | **64.0%** | +21.0 pp | 47.0% |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | 68.0% | **84.0%** | **84.0%** | +0.0 pp | 76.0% |


# D0 Baseline Report: Video-Only DINOv2-Patch Slim BPP on 5% LIBERO-Gen (`S5`)

## 1. Protocol & Feature Parity Gate (Step 0)
- Workspace: `exp_d/d0` | Seed: `42` | Chunk grid: `stride=16` (`W=0`, strictly independent 16-frame chunks)
- Video-only prompt contract: prompt chunks consume only cached DINOv2 spatial patches `(4, 2, 256, 768)` (no actions, no proprioception).
- Note on live MuJoCo query history: offline training uses stride-4 cached `[t-4, t]`; unmodified official harnesses (`e30.eval_combination_cl`, `e21.eval_closed_loop`) send `[t-1, t]` over the Unix socket.
- Step 0 Parity Gate (`Dinov2WithRegistersModel` `bfloat16` online vs offline FP16 cache): **PASS** | overall `mean_patch_cos = 1.0` (gate `> 0.999`) | `max_abs_diff = 0.0` (gate `< 0.02`).
  - `combination`: `PASS` (eps=5, mean_cos=1.0, max_abs=0.0)
  - `chain`: `PASS` (eps=5, mean_cos=1.0, max_abs=0.0)

## 2. Model Parameter Breakdown, Training Wall-Clock Time & Inference Latency
| Submodule | Parameters | Share |
| --- | ---: | ---: |
| FactorizedPatchTokenizer (shared 768->384) | 309,120 (0.31M) | 0.6% |
| ChunkEncoder (3-layer Perceiver, excl. tokenizer) | 7,106,688 (7.11M) | 14.5% |
| CurObsEncoder (2-layer Perceiver, excl. tokenizer) | 4,738,560 (4.74M) | 9.7% |
| PromptReader (4-layer TransformerDecoder + 4 sinks + cond proj) | 9,549,504 (9.55M) | 19.5% |
| Slim ActionDecoder (ConditionalUnet1D [128,256,512]) | 27,336,458 (27.34M) | 55.7% |
| **Total D0 Slim BPP** | **49,040,330 (49.04M)** | **100.0%** |
| Prior CLIP `X_Res_Vis` (`down_dims=[256,512,1024]`) | 156,100,000 (156.10M) | 3.18x larger |

- Standalone `B=1` inference latency (`M=16` chunks, RTX 6000D, BF16): Online DINOv2 (2 frames x 2 views) = `14.49 ms`, Policy + DDIM-16 = `139.81 ms`, **Total per replan = `154.29 ms`** (`12.86 ms` amortized per 20Hz env step over 12 executed actions).

## 3. Offline Diagnostics: Training Cost, Latent `eRank(p_m)` / `eval_std`, and `Val MSE10 / Grip`
- Arm 2 Orig `ChunkEncoder` 16K-step pretraining (`B=64, dropout=0.1, detach_target=True, lambda_cov=0.04`): wall=88.4 min, final `pred_loss=0.15815`, `var_loss=0.50615`, `cov_loss=3.09684`, `train_std_mean=0.4939`.
- Arm 2 v2 `ChunkEncoder` 16K-step pretraining (`B=512, dropout=0.0, detach_target=False, lambda_cov=0.02`): wall=309.0 min, final `pred_loss=0.01852` (vs zero-pred `sl1_zero=0.4101`), `var_loss=0.03216`, `cov_loss=9.39554`, `eval_std=0.9811`, `consec_cos=0.8093`.

| Arm | Benchmark | Steps | Wall Time | Peak VRAM | `eRank(p_m)` | `eval_std` | Best Val Cross MSE10 | Wrong/Cross | NoDemo/Cross | Val Grip Acc | Val `max_w` | Val Sink |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d0_bpp_e2e_s5` | combination | 20,000 | 638.0m | 17.5 GiB | 138.83 | 1.2746 | 0.03358 (@16000) | 1.40x | 2.32x | 93.07% | 0.3383 | 0.1558 |
| `d0_bpp_e2e_s5` | chain | 32,178 | 1066.1m | 34.8 GiB | 222.68 | 1.2489 | 0.02270 (@32172) | 1.25x | 2.43x | 95.63% | 0.2498 | 0.0323 |
| `d0_bpp_singlevid_s5` | combination | 20,000 | 166.4m | 1.8 GiB | 316.01 | 0.0251 | 0.03886 (@16000) | 1.20x | 2.50x | 92.16% | 0.4078 | 0.4804 |
| `d0_bpp_singlevid_s5` | chain | 32,178 | 171.7m | 32.8 GiB | 395.33 | 0.0256 | 0.03053 (@29491) | 1.10x | 1.90x | 94.56% | 0.4210 | 0.5819 |
| `d0_bpp_singlevid_v2_s5` | combination | 20,000 | 60.4m | 14.9 GiB | 346.26 | 0.9783 | 0.03772 (@12000) | 1.14x | 1.95x | 93.10% | 0.3098 | 0.0013 |
| `d0_bpp_singlevid_v2_s5` | chain | 32,178 | 95.5m | 32.8 GiB | 533.32 | 0.9896 | 0.02905 (@26810) | 1.06x | 1.51x | 94.93% | 0.2561 | 0.0049 |

## 4. Closed-Loop Results: LIBERO-Gen Spatial Combination Unseen-10 (`seed_base=2000`)
| Method | Default (500) | Shifted (500) | **Mean (N=1,000)** | CF (200) | No-Demo (200) | `mean_max_w` | Sink Mass | `wb` | `wp` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E34-D (CLIP) | 40.2% | 40.8% | **40.5%** | 1.5% | 0.0% | 0.2104 | - | 5 | 533 | 57 |
| E42 Rel-Reuse-v2 (16f, CLIP) | 43.6% | 45.6% | **44.6%** | 1.5% | 0.0% | 0.4831 | - | 1 | 497 | 56 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 33.2% | 25.4% | **29.3%** | 4.0% | 0.0% | 0.3147 | 0.1682 | 21 | 533 | 153 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) | 3.0% | 5.0% | **4.0%** | 0.5% | 0.0% | 0.3916 | 0.4772 | 346 | 403 | 211 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) | 1.2% | 1.4% | **1.3%** | 0.5% | 0.5% | 0.3056 | 0.0011 | 282 | 387 | 318 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`combination`, N=1,000 `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10` / `n01` | McNemar `p` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 4.00% | 29.30% | -25.30 | [-28.30, -22.30] | 23 / 276 | 3.03e-56 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 1.30% | 29.30% | -28.00 | [-30.90, -25.10] | 10 / 290 | 1.42e-72 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) | 1.30% | 4.00% | -2.70 | [-4.10, -1.30] | 11 / 38 | 0.0001 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) vs E34-D (CLIP) | 29.30% | 40.50% | -11.20 | [-15.00, -7.40] | 132 / 244 | 8.12e-09 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) vs E42 Rel-Reuse-v2 (16f, CLIP) | 29.30% | 44.60% | -15.30 | [-19.10, -11.40] | 126 / 279 | 2.09e-14 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs E34-D (CLIP) | 4.00% | 40.50% | -36.50 | [-39.80, -33.20] | 22 / 387 | 2.30e-87 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs E42 Rel-Reuse-v2 (16f, CLIP) | 4.00% | 44.60% | -40.60 | [-43.90, -37.30] | 20 / 426 | 2.99e-100 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs E34-D (CLIP) | 1.30% | 40.50% | -39.20 | [-42.30, -36.10] | 7 / 399 | 4.22e-108 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs E42 Rel-Reuse-v2 (16f, CLIP) | 1.30% | 44.60% | -43.30 | [-46.40, -40.20] | 6 / 439 | 2.33e-121 |

## 5. Closed-Loop Results: LIBERO-Gen Goal Chain (`seed_base=1000`)
| Method | Default (500) | Shifted (500) | **Mean (N=1,000)** | CF DFR (500) | CF OrigSR | No-Demo (200) | `mean_max_w` | Sink Mass | `s1_timeout` | `s1_reg` | `wt` | `grasp_no_sg` | `ng` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E34-D (CLIP) | 64.6% | 63.2% | **63.9%** | 65.6% | 0.0% | 0.0% | 0.1683 | - | 181 | 21 | 2 | 149 | 8 |
| E42 Rel-Reuse-v2 (16f, CLIP) | 64.6% | 64.6% | **64.6%** | 59.4% | 0.4% | 0.5% | 0.5401 | - | 218 | 20 | 1 | 104 | 11 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 41.8% | 37.0% | **39.4%** | 37.8% | 0.4% | 0.0% | 0.2184 | 0.021 | 292 | 37 | 1 | 263 | 13 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) | 0.4% | 0.4% | **0.4%** | 0.8% | 0.2% | 0.0% | 0.412 | 0.5502 | 57 | 5 | 11 | 839 | 84 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) | 1.4% | 1.6% | **1.5%** | 1.4% | 0.4% | 0.0% | 0.2265 | 0.0009 | 146 | 11 | 10 | 758 | 60 |

### Paired Exact Two-Sided McNemar & 95% Bootstrap CIs (`chain`, N=1,000 `default + shifted`)
| Comparison (`A vs B`) | A SR | B SR | Diff (pp) | 95% CI (pp) | `n10` / `n01` | McNemar `p` |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 0.40% | 39.40% | -39.00 | [-42.10, -36.00] | 1 / 391 | 7.79e-116 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) | 1.50% | 39.40% | -37.90 | [-41.00, -34.90] | 4 / 383 | 5.90e-108 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) | 1.50% | 0.40% | +1.10 | [+0.30, +2.00] | 15 / 4 | 0.0192 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) vs E34-D (CLIP) | 39.40% | 63.90% | -24.50 | [-28.30, -20.60] | 93 / 338 | 9.58e-34 |
| D0 Arm 1: `d0_bpp_e2e_s5` (DINOv2) vs E42 Rel-Reuse-v2 (16f, CLIP) | 39.40% | 64.60% | -25.20 | [-29.10, -21.40] | 95 / 347 | 8.83e-35 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs E34-D (CLIP) | 0.40% | 63.90% | -63.50 | [-66.50, -60.50] | 2 / 637 | 1.79e-187 |
| D0 Arm 2: `d0_bpp_singlevid_s5` (DINOv2, orig B=64/drop=0.1) vs E42 Rel-Reuse-v2 (16f, CLIP) | 0.40% | 64.60% | -64.20 | [-67.10, -61.20] | 3 / 645 | 7.77e-188 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs E34-D (CLIP) | 1.50% | 63.90% | -62.40 | [-65.50, -59.50] | 2 / 626 | 3.55e-184 |
| D0 Arm 2-v2: `d0_bpp_singlevid_v2_s5` (DINOv2, B=512/drop=0/no-detach) vs E42 Rel-Reuse-v2 (16f, CLIP) | 1.50% | 64.60% | -63.10 | [-66.10, -60.10] | 4 / 635 | 6.07e-183 |

## 6. Diagnostic Analysis & Observations

1. **End-to-End Slim BPP (`Arm 1: d0_bpp_e2e_s5`)**:
   - Under the strict 5% `S5` budget (`369` Combination / `700` Chain episodes), zero unlabeled pretraining, strictly independent 16-frame video-only DINOv2 patch prompts (`W=0`), and `49.04M` total parameters (`3.18x` smaller than `156.10M` CLIP `X_Res_Vis`; `ActionDecoder` reduced `3.92x` from `107.04M` to `27.34M`), `Arm 1` reaches `29.30%` pooled SR on Combination Unseen-10 (`33.20%` default / `25.40%` shifted; `wb = 21/1,000 = 2.1%`, `no_demo = 0.0%`) and `39.40%` pooled SR on Goal Chain (`41.80%` default / `37.00%` shifted; `CF DFR = 37.80%` vs. `OrigSR = 0.40%`; `no_demo = 0.0%`, `wt = 1/1,000 = 0.1%`).
   - Learned chunk representations maintain non-collapsed scale and moderate effective rank (`eRank = 138.83` Combination / `222.68` Chain; `eval_std = 1.2746 / 1.2489`), low sink mass (`0.1682` Combination / `0.0210` Chain), and clear cross-demo sensitivity (`Wrong/Cross = 1.40x / 1.25x`).
   - Relative to `156.10M` pretrained CLIP `X_Res_Vis` baselines (`E34-D` `40.50% / 63.90%`; `E42 Rel-Reuse-v2 16f` `44.60% / 64.60%`), `Arm 1` is lower by `-11.20 / -15.30 pp` on Combination and `-24.50 / -25.20 pp` on Goal Chain (`p < 10^-8`), with dominant failures in placement accuracy (`wp = 533/1,000` on Combination) and second-stage completion (`s1_timeout = 292/1,000`, `grasp_no_sg = 263/1,000` on Chain).

2. **Frozen Single-Video VICReg (`Arm 2 Orig` vs. Repaired `Arm 2 v2`)**:
   - **Dropout-VICReg Collapse in `Arm 2 Orig` (`B=64, dropout=0.1, detach_target=True, lambda_cov=0.04`)**: Because `PerceiverLayer` ends with FFN `Dropout(0.1)` and no trailing LayerNorm, `ChunkEncoder` satisfied VICReg variance and off-diagonal covariance penalties during `train()` via independent per-coordinate Bernoulli dropout noise (`train_std = 0.4939`) on top of a near-constant output vector. When frozen in `.eval()` mode, deterministic `eval_std` collapsed to `0.0251` (Combination) / `0.0256` (Chain). Consequently, `PromptReader` routed `47.7%–55.0%` of attention mass into the 4 Attention Sink tokens, yielding `4.00%` Combination SR (`wb = 346/1,000`) and `0.40%` Chain SR (`grasp_no_sg = 839/1,000`).
   - **Repaired Non-Collapsed `Arm 2 v2` (`B=512, dropout=0.0, detach_target=False, lambda_cov=0.02`)**: Disabling dropout during pretraining, removing stop-gradient on the unnormalized online target `z_{m+1}` (which otherwise caused positive-feedback mean drift), and scaling batch size to `B=512` (`D/(B-1) = 6.0` vs. `48.7`) eliminated representation collapse (`eval_std = 0.9783 / 0.9896`, `eRank = 346.26 / 533.32`, final `pred_loss = 0.0185` vs. `sl1_zero = 0.4101`, `consec_cos = 0.809`) and reduced closed-loop sink mass to `0.0011` (Combination) / `0.0009` (Chain). On Goal Chain, `Step1` completion rose from `6.6%` to `17.3%` and pooled SR rose from `0.40%` to `1.50%` (`+1.10 pp`, `p = 0.0192`).
   - **Persistent Structural Bottleneck**: Even without collapse or sink dumping, frozen single-video `Arm 2 v2` remains at `1.30%` Combination (`-28.00 pp` vs. `Arm 1`, `p = 1.42e-72`; `wb = 282/1,000`) and `1.50%` Chain (`-37.90 pp` vs. `Arm 1`, `p = 5.90e-108`), with weak offline demo selectivity (`Wrong/Cross = 1.14x / 1.06x`). Three structural factors distinguish `Arm 2 v2` from `Arm 1` and prior CLIP `X_Res_Vis` models: (a) next-chunk SmoothL1 + VICReg on 0.8s chunks favors static scene continuity rather than action/motion dynamics (`L_LAM / L_CVGeo`) or cross-demo alignment (`L_reuse`); (b) D0's unified `PromptReader` consumes only frozen `p_m` without raw demo visual matching keys (`h_mem`) or explicit `L_align`; and (c) freezing `ChunkEncoder` also freezes the shared `FactorizedPatchTokenizer` used by `CurObsEncoder`.

3. **Compute & Latency Notes**:
   - Wall-clock durations in Section 3 report cumulative recorded training time (`Arm 1 Chain` resumed from step `10,000` with 3-GPU heterogeneous DDP `[128, 64, 64]` on GPUs 2/0/1).
   - Batched closed-loop server latency averaged `54–69 ms/request` across 16 concurrent MuJoCo workers; standalone `B=1` median latency on RTX 6000D (BF16, `M=16`) is `154.29 ms/replan` (`14.49 ms` online DINOv2 + `139.81 ms` policy DDIM-16; `12.86 ms` amortized per 20Hz env step).



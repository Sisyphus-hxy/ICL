# D8 — Variable-Duration Cross-Demonstration Reuse: Experiment Report

> **Experiment Scope**: Purely-visual variable-duration behavior segmentation on unlabeled LIBERO-Gen videos, followed by controlled pretraining (`D8-LAM`, `D8-Reuse`, `D8-Aligned`) and full offline (`D6.1`/`D6.3`) + official MuJoCo closed-loop (`N=1,000 + CF + NoDemo`) evaluation against historical fixed-16 baselines (`D2 LAM_Base`, `D3-CellReuse`).
> **Hardware**: Physical GPUs 2, 4, 5 (`RTX 6000D`, 85.6 GiB) and 6 (`RTX PRO 6000 Blackwell`, 97.9 GiB), PyTorch `2.8.0+cu128` with `SDPBackend.CUDNN_ATTENTION`.
> **Strict Protocol Invariants**: Zero action/gripper/Task-ID/simulator-state inputs in segmentation; Phase 0 selection strictly on Val (`0` test episodes); frozen Anchor `E0` (`sha=7da3f4dfc0de06bb`, `stage1_4000.pt`); fixed-16 future target strictly disjoint and after segment end; zero D4/D6/D7 auxiliary losses; unmodified `37.54M` (`37,539,051`) downstream `D2CompactPolicy` (`Q4x4`, `5% S5`, `H=12`, Uniform sampling, pure Diffusion loss).

---

## 1. Executive Summary & Core Answers

### Headline Findings

1. **Phase 0 (Offline Visual Segmentation, Val-Only) passed cleanly**: The D4.2 unsupervised visual boundary detector (`d42_mid_cap12`, segment range `12..48` raw frames = `0.6s..2.4s`, median `24–28` raw frames) strictly dominated Fixed-24/32/48, official UVD (both CLS and 4×4 patch features), and count-/length-matched random controls on boundary F1 (`±4/±8/±16f`), cross-stage mixing, stage purity, intact local operations, and frozen D3 cross-demo retrieval—while cutting per-demo token budgets by **42–45%** relative to fixed-16 (`368 -> 208` tok/ep on Combination Val; `481 -> 263` tok/ep on Goal Chain Val).
2. **Phase 2 Closed-Loop Outcome (Clear Negative Result vs Fixed-16)**: Replacing fixed 16-frame (`0.8s`) behavior units with variable-duration `d42_mid_cap12` segments (`0.6s..2.4s`) compressed into a single `(32, 768)` snapshot **significantly degraded closed-loop execution on both benchmarks** and **failed to break the fixed-16 `D3-CellReuse` ceiling** (`Combo 44.60%`, `Chain 52.70%`):
   - **Combination Unseen-10 (`N=1,000`)**: `D2 LAM_Base` **`38.10%`**, `D3-CellReuse` **`44.60%`**, `D8-LAM` **`33.00%`**, `D8-Reuse` **`31.70%`**, `D8-Aligned` **`35.10%`**.
   - **Goal Chain (`N=1,000`)**: `D2 LAM_Base` **`50.20%`**, `D3-CellReuse` **`52.70%`**, `D8-LAM` **`41.70%`**, `D8-Reuse` **`43.10%`**, `D8-Aligned` **`38.30%`**.
3. **Answers to the 5 Core Research Questions**:
   - **(1) `D8-LAM` vs `LAM_Base` (Adaptive units alone, Reuse OFF)**: Statistically significant degradation on both benchmarks—**`-5.10 pp`** on Combination (`33.00% vs 38.10%`, `p = 0.0026`) and **`-8.50 pp`** on Goal Chain (`41.70% vs 50.20%`, `p = 2.25e-6`). Notably, on Combination `Non-BiB` (`700` eps), `D8-LAM` matches `LAM_Base` identically (`45.57% vs 45.43%`, `+0.14 pp`, `p = 1.0`) using 42% fewer tokens; the entire Combination drop comes from a **`-17.33 pp` collapse on Bowl-in-Bowl (`BiB`, `21.00% -> 3.67%`, `p < 1e-10`)**.
   - **(2) `D8-Reuse` vs `D8-LAM` (Reuse gain on variable-duration units)**: Offline representation diagnostics show strong Reuse benefits (`Combo RelDS +9.6 pp`, `Bal3 SwitchScore +0.236`, `D6.1 All8 R² +0.156`, `Chain xObjBeh +11.9 pp`, `Donor Necessity Soft R² = 0.457 / 0.582`), but closed-loop Reuse gains are weak or absent: **`-1.30 pp`** on Combination (`31.70% vs 33.00%`, `p = 0.434`) and **`+1.40 pp`** on Goal Chain (`43.10% vs 41.70%`, `p = 0.462`).
   - **(3) `D8-Reuse` vs `D3-CellReuse` (Breaking fixed-16 ceiling?)**: **No.** `D8-Reuse` trails `D3-CellReuse` by **`-12.90 pp`** on Combination (`31.70% vs 44.60%`, `p = 9.42e-15`) and **`-9.60 pp`** on Goal Chain (`43.10% vs 52.70%`, `p = 1.28e-7`).
   - **(4) `D8-Aligned` vs `D8-Reuse` (Independent contribution of cross-speed temporal progress alignment)**: **Genuine cross-speed alignment gain offline, split closed-loop effect across benchmarks.** Offline cross-speed (`|ΔL| >= 3 s4`) Reuse Gain improved substantially (`Combo +0.413 vs +0.371`; `Chain +0.574 vs +0.488`). In closed-loop, `D8-Aligned` significantly **improved Combination by `+3.40 pp`** (`35.10% vs 31.70%`, `p = 0.0315`, rescuing `BiB` `+5.00 pp` from `6.00% -> 11.00%`), but significantly **degraded Goal Chain by `-4.80 pp`** (`38.30% vs 43.10%`, `p = 0.0085`), because the auxiliary `P=4` progress-aligned branch absorbed reuse supervision away from the single `(32, 768)` pooled vector consumed by the frozen-interface policy.
   - **(5) Variable vs Fixed Reuse Increment (Paired Difference-in-Differences)**: Adaptive granularity **did not amplify closed-loop cross-demo Reuse**. On Combination, the Reuse increment dropped from `+6.50 pp` (fixed-16) to `-1.30 pp` (`D8-Reuse`, `DiD = -7.80 pp`, `95% CI [-12.3, -3.3]`, `p = 0.001`) or `+2.10 pp` (`D8-Aligned`, `DiD = -4.40 pp`, `95% CI [-8.9, 0.0]`, `p = 0.055`). On Goal Chain, `D8-Reuse`'s increment (`+1.40 pp`) was statistically indistinguishable from fixed-16 (`+2.50 pp`, `DiD = -1.10 pp`, `p = 0.661`), while `D8-Aligned` had a negative interaction (`DiD = -5.90 pp`, `p = 0.026`).
4. **Root Cause (Verified Quantitatively)**: Under the single-vector `(32, 768)` per-segment bottleneck and unmodified discrete-index downstream Reader, merging `28–48` raw frames (`1.4s–2.4s`) into one temporal-anchor-pooled snapshot destroys the sub-second kinematic resolution required by `H=12` (`0.6s`) closed-loop execution—specifically: (a) **`72.7%` of `BiB` release segments span `32–48` raw frames (`1.6s–2.4s`)**, causing D6.1 `BiB_dyn5 R²` to fall from `0.770 -> 0.510` and `BiB` SR to collapse; (b) **Goal Chain Stage 2 is compressed from `6.65` chunks down to `3.56` chunks (`53.5%`)**, driving `step1_only_timeout` up from `206 -> 298`; (c) discrete chunk-index jitter nearly doubles for grasp (`0.075 vs 0.040`) and rises `+58%` for Chain Stage-2 onset (`0.057 vs 0.036`), weakening demo reliance (`NoDemo/Cross`: `3.43x -> 2.58–2.96x`); and (d) `z_op` cross-task similarity drops sharply across variable-length segments (`Grp SS_DG W`: `96.8% -> 76.1%`, `Bal3 Flip`: `89.9% -> 69.3%`) even while the learned Router itself improves (`Rel DS_SG W`: `34.5% -> 45.2%`).

---

## 2. Phase 0: Training-Free Visual Segmentation Diagnostics (Val-Only)

All segmenters were evaluated strictly on held-out **Val** splits (**Combination Val `N=670`**, **Goal Chain Val `N=1,555`**; **0 test episodes**) using purely visual frozen DINOv2 features (`caches/dinov2_reg_b14_s4_liberogen` and `caches/dinov2_p4x4_s4_liberogen`). Ground-truth 20Hz physical events (grasp/release transitions, kinematic velocity-minima micro-boundaries, and macro stage transitions) were extracted solely for offline auditing via [phase0_gt_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/phase0_gt_audit.py) and evaluated by [phase0_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/phase0_diag.py).

Full Phase 0 tables and visual trajectory overlays are stored in [PHASE0_REPORT.md](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/PHASE0_REPORT.md) and [phase0_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/phase0_summary.json):
- Trajectory boundary visualizations: [fig_combination_trajectories.png](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/figures/fig_combination_trajectories.png), [fig_chain_trajectories.png](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/figures/fig_chain_trajectories.png)
- Pareto trade-off curves: [fig_phase0_tradeoff.png](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/figures/fig_phase0_tradeoff.png)

### 2.1 Combination Val (`N = 670` eps, `mean_T = 176.5f`, `mean_s4 = 44.5`)

| Segmenter | Family | Segs/Ep | Tok/Ep | Len Raw (med/mean/p95/max) | Kin F1 ±4/±8/±16 | Grasp/Rel R@±8 | EvtErr Med | xStg≥20% ↓ | Kin Pur ↑ | OverSeg ↓ | Intact≥70% ↑ | Frozen D3 Stg T1 | D3 MotCos | B80 GrpSS/RelDS Cov | D3 `ctxStart` Gain |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_16` | fixed | 11.49 | 368 | 16/15.4/16/16 | 35.9/55.5/61.2% | 100.0/99.2% | 4.0f | 24.1% | 89.0% | 60.8% | 37.3% | 82.6% | 0.802 | 43.2/33.7% | +0.2919 |
| `fixed_24` | fixed | 7.83 | 251 | 24/22.5/24/24 | 32.3/49.2/71.2% | 77.2/70.0% | 6.0f | 34.0% | 84.4% | 51.3% | 51.2% | 83.4% | 0.799 | 56.0/46.3% | +0.3016 |
| `fixed_32` | fixed | 6.00 | 192 | 32/29.4/32/32 | 28.6/44.7/67.3% | 56.7/51.5% | 8.0f | 40.2% | 80.8% | 41.5% | 61.1% | 82.6% | 0.785 | 65.5/57.6% | +0.2494 |
| `fixed_48` | fixed | 4.15 | 133 | 48/42.5/48/48 | 29.6/42.6/57.8% | 62.8/32.4% | 9.0f | 50.4% | 76.6% | 22.6% | 76.9% | 79.5% | 0.780 | 79.2/71.0% | +0.0566 |
| `d42_cached` | d42 | 4.21 | 135 | 36/42.0/84/148 | 46.8/58.9/63.7% | 85.7/17.3% | 8.0f | 42.1% | 80.4% | 21.4% | 84.4% | 82.5% | 0.831 | 80.2/69.1% | +0.2388 |
| **`d42_mid_cap12` (Selected)** | **d42** | **6.51** | **208** | **24/27.1/44/48** | **44.4/57.9/65.9%** | **88.4/34.8%** | **7.0f** | **32.4%** | **85.0%** | **43.4%** | **66.9%** | **84.2%** | **0.837** | **62.3/54.7%** | **+0.2963** |
| `d42_fine_cap10` | d42 | 7.51 | 240 | 23/23.5/40/40 | 43.8/57.4/66.0% | 90.5/42.8% | 6.0f | 29.2% | 86.4% | 48.4% | 60.7% | 84.0% | 0.838 | 56.7/48.3% | +0.3123 |
| `uvd_cls_g015_m4` | uvd | 2.60 | 83 | 67/67.9/112/182 | 19.7/31.6/41.7% | 36.0/0.8% | 30.0f | 64.7% | 66.5% | 8.4% | 93.3% | 69.2% | 0.747 | 93.2/84.1% | +0.1556 |
| `uvd_p4x4_g015_m4_cap12` | uvd | 6.15 | 197 | 28/28.7/48/48 | 36.6/53.5/64.9% | 77.6/41.9% | 6.0f | 36.4% | 82.3% | 42.0% | 67.3% | 80.3% | 0.784 | 65.9/59.0% | +0.2581 |
| `rand_match_d42_mid_cap12` | random | 6.51 | 208 | 26/27.1/44/48 | 30.4/47.2/64.8% | 60.0/39.5% | 8.6f | 37.8% | 81.3% | 46.2% | 61.3% | 77.5% | 0.769 | 62.9/53.8% | +0.2978 |

### 2.2 Goal Chain Val (`N = 1,555` eps, `mean_T = 233.1f`, `mean_s4 = 58.7`)

| Segmenter | Family | Segs/Ep | Tok/Ep | Len Raw (med/mean/p95/max) | Kin F1 ±4/±8/±16 | Mac F1@±8 | Grasp/Rel R@±8 | EvtErr Med | xStg≥20% ↓ | Kin Pur ↑ | OverSeg ↓ | Intact≥70% ↑ | D3 xScStg/xScBeh | D3 MotCos | B176 xScCands | D3 `ctxStart` Gain |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_16` | fixed | 15.04 | 481 | 16/15.5/16/16 | 38.8/61.0/67.6% | 36.3% | 100.0/100.0% | 4.0f | 28.4% | 87.0% | 54.6% | 40.4% | 84.3/76.2% | 0.803 | 21.1 | +0.3307 |
| `fixed_24` | fixed | 10.20 | 326 | 24/22.9/24/24 | 33.3/54.0/75.1% | 34.8% | 68.1/68.8% | 6.0f | 42.1% | 81.4% | 43.7% | 55.0% | 82.8/75.6% | 0.803 | 22.0 | +0.3471 |
| `fixed_32` | fixed | 7.78 | 249 | 32/30.0/32/32 | 27.8/45.6/69.5% | 31.1% | 50.4/48.8% | 9.0f | 49.8% | 76.8% | 34.3% | 65.1% | 81.5/72.7% | 0.781 | 21.1 | +0.2195 |
| `fixed_48` | fixed | 5.35 | 171 | 48/43.6/48/48 | 24.0/38.8/55.6% | 31.0% | 40.8/34.2% | 11.0f | 63.3% | 70.5% | 19.1% | 79.8% | 78.6/70.0% | 0.787 | 21.4 | -0.0053 |
| `d42_cached` | d42 | 5.43 | 174 | 40/43.0/80/138 | 44.9/54.9/59.3% | 55.4% | 97.2/37.7% | 4.0f | 44.5% | 75.9% | 21.3% | 83.4% | 85.2/80.3% | 0.836 | 25.7 | +0.2484 |
| **`d42_mid_cap12` (Selected)** | **d42** | **8.21** | **263** | **28/28.4/44/48** | **43.8/57.5/65.7%** | **48.8%** | **98.1/61.3%** | **3.0f** | **38.8%** | **81.3%** | **39.1%** | **68.2%** | **86.4/81.1%** | **0.846** | **25.8** | **+0.3315** |
| `d42_fine_cap10` | d42 | 9.78 | 313 | 24/23.8/39/40 | 42.5/57.6/66.5% | 46.5% | 98.4/77.1% | 3.0f | 37.1% | 82.7% | 46.0% | 60.5% | 85.1/80.0% | 0.841 | 25.6 | +0.3630 |
| `uvd_cls_g015_m4` | uvd | 3.49 | 112 | 64/66.8/117/221 | 21.2/31.0/40.4% | 32.0% | 43.3/14.4% | 20.0f | 66.7% | 62.0% | 17.0% | 90.8% | 77.1/68.5% | 0.771 | 26.4 | +0.1304 |
| `uvd_p4x4_g015_m4_cap12` | uvd | 7.97 | 255 | 28/29.2/48/48 | 38.9/54.9/65.9% | 42.1% | 80.3/57.9% | 5.0f | 42.1% | 79.2% | 35.5% | 71.4% | 80.2/72.5% | 0.781 | 22.5 | +0.2539 |
| `rand_match_d42_mid_cap12` | random | 8.21 | 263 | 28/28.4/44/48 | 29.2/47.3/65.0% | 36.4% | 58.3/62.8% | 7.0f | 47.8% | 76.9% | 40.1% | 64.7% | 78.5/70.5% | 0.760 | 22.8 | +0.3130 |

### 2.3 Phase 0 Decision & Frozen Segment Cache

- **Why UVD underperformed**: Official UVD (backward Nadaraya-Watson RBF kernel regression on embedding distance to the final frame `e_T` + monotonicity break) severely under-segments tabletop pick-and-place videos (`N = 2.0–3.5` segments/ep, `F1@8 = 20–39%`, `xStg≥20% = 57–78%`) because distance to the terminal frame drops mostly monotonically with only 1–2 breaks. Even after capping max segment length at 12 s4-frames (`uvd_p4x4_g015_m4_cap12`), it consistently trailed `d42_mid_cap12` across F1, cross-stage mixing, and frozen D3 retrieval.
- **Why `d42_mid_cap12` was selected and frozen**: At matched token budget (`208` tok Combo / `263` tok Chain, ~`55%` of `fixed_16`), `d42_mid_cap12` (`z_thresh=0.15, min_dist=4, margin=4, max_peaks=16, max_seg_s4=12, min_seg_s4=3`) outperformed `fixed_24`/`fixed_32`, UVD, and matched random simultaneously on Kin F1 (`+8.7 to +13.2 pp` over fixed-24/32, `+10.2 to +10.7 pp` over matched random), cross-stage mixing (`-5.4 to -11.0 pp`), intact operations (`+28–30 pp` vs `fixed_16`), and frozen D3 cross-demo behavior retrieval (`Chain xScBeh 81.1% vs 76.2% fixed_16 / 70.5% rand_match`).
- **Frozen Cache Built Across All 23,310 Episodes**: [d42_mid_cap12_all.npz](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/segments/d42_mid_cap12_all.npz) (`181,824` segments total; `mean = 7.80` segs/ep; `max = 20` segs/ep `<= MAX_DEMO_LEN=50`; `seg_len_s4: min=3, med=7.0, mean=7.03, p95=11.0, max=12`, spanning a `4×` duration range of `12..48` raw frames).
- **Early Warning Recorded in Phase 0**: Combination Release Recall @±8f was only `34.8%` (vs `61.3%` on Goal Chain and `99.2%` on `fixed_16`) because Combination episodes terminate ~14–16 raw frames after object release—inside D4.2's outer `margin=4` s4-frame (`16` raw frame) boundary blackout zone. This warning proved directly predictive of the Phase 2 `BiB` closed-loop collapse.

---

## 3. Phase 1: Variable-Duration Behavior Unit Pretraining

All three D8 arms branched identically from the shared D2 Stage-1 Bootstrap checkpoint (`stage1_4000.pt`, frozen Anchor `E0 sha=7da3f4dfc0de06bb`, `target_y_rms = 0.7253`) and trained `4K -> 16K` (`12,000` steps, global batch `B = 256` = `176` Chain + `80` Combo, Anchor GradCalib at `{4250, 5000, 8500}`, zero D4/D6/D7 aux losses, fixed-16 future strictly after segment end `[b .. b+3]`):

- **`D8-LAM`** ([model.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/model.py)): `D8SpatialBehaviorEncoder` with padded variable-length `st_transformer` (`L <= 12`, cuDNN FlashAttention), preserved raw `temporal_pos_emb` + zero-init `duration_mlp([log(L/4), (L-4)/12])`, Reuse OFF (`mode="lam_only"`).
- **`D8-Reuse`**: Identical encoder + full `D3-CellReuse` Active-Cell Reuse (`Global Router`, top-16 active cells, top-16 cross-demo donors, cell-wise spatial payload) operating at whole-segment granularity.
- **`D8-Aligned`**: `D8-Reuse` + within-segment relative temporal progress alignment (`tau_k = k / max(L-1, 1)` Fourier progress embedding, `P=4` `ProgressAlignedTemporalResampler`, cross-demo progress-aligned routing `pA`, and monotonic-prior `4×4` soft progress warping between query and donor segments of differing durations).

### 3.1 Parameters, Compute, Token Budget & Final Validation Telemetry (`step=16,000`)

| Arm | Enc / Total Params | Wall Time (`4K→16K`) | Speed (`it/s`) | Peak VRAM | Mean Valid `s4`/Seg (Pad Eff.) | Valid / Padded Patch Tok/Step | Exported Demo Segs (Tok/Ep) Combo / Chain | Final `z_op` eRank / Aniso | Final `z_ctx` eRank | Pretrain Val `Soft R²` / `Null R²` / `Shuf R²` | Val `Gain` / `xSpd Gain` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `D2 LAM_Base` (fixed-16) | 42.57M / 54.63M | 35.6m | 6.14 | 59.5 GiB | 4.00 (100%) | 32,768 / 32,768 | 11.5 (368) / 15.0 (481) | 137.7 / — | 172.6 | — | — |
| `D3-CellReuse` (fixed-16) | 42.57M / 53.93M | 50.5m | 4.07 | 60.2 GiB | 4.00 (100%) | 32,768 / 32,768 | 11.5 (368) / 15.0 (481) | 152.4 / — | 112.8 | 0.490 / 0.252 / — | +0.299 / — |
| `D8-LAM` | 42.68M / 54.73M | 75.9m | 2.68 | 71.0 GiB | 7.001 (58.3%) | 57,352 / 98,304 | 6.81 (217.8) / 8.78 (281.0) | 118.4 / 0.545 | 150.3 | — | — |
| `D8-Reuse` | 42.68M / 54.04M | 91.9m | 2.20 | 70.9 GiB | 7.001 (58.3%) | 57,355 / 98,304 | 6.81 (217.8) / 8.78 (281.0) | 160.1 / 0.242 | 109.4 | 0.529 / 0.178 / -0.153 | +0.472 / +0.408 |
| `D8-Aligned` | 45.15M / 56.87M | 79.9m* | 2.53* | 71.2 GiB | 7.001 (58.3%) | 57,355 / 98,304 | 6.81 (217.8) / 8.78 (281.0) | 167.4 / 0.301 | 100.7 | **0.560** / 0.175 / -0.050 | **+0.516 / +0.494** |

*\*`D8-Aligned` ran on RTX PRO 6000 Blackwell (GPU 6); `D8-LAM` and `D8-Reuse` ran on RTX 6000D (GPUs 4 and 5). All three verified exact `E0` SHA invariance (`7da3f4dfc0de06bb`) at every eval checkpoint. `D8-Reuse` and `D8-Aligned` were seamlessly resumed from atomic `step=14,000` checkpoints after an initial shared tmux server exit when `D8-LAM` completed; isolated per-session tmux sockets were used thereafter.*

**Compute Trade-off**: Pretraining per step sees `1.75×` more valid visual tokens (`57.4K vs 32.8K`) and `3.0×` padded tokens (`98.3K vs 32.8K`, `58.3%` padding efficiency), increasing pretraining wall time by ~`1.8×` (`92m vs 51m`), while **downstream S5 policy training is ~2–3× faster** (`22.7m vs 72.9m` on Combo; `42.6m vs 147.1m` on Chain, peak VRAM `8.6/14.2 GiB` vs `11.5/18.5 GiB`) because downstream demos contain **42–45% fewer tokens**.

---

## 4. Phase 2A: Offline Diagnostics (D6.1 Fine Probing & D6.3 Reuse / Stage Switching)

Evaluated via [eval_d61_d63_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/eval_d61_d63_diag.py) -> [d8_d61_d63_diag_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/diagnostics/d8_d61_d63_diag_seed42.json) on held-out Combination (`1,170` eps = Val `670` + Test `500`, `7,972` segments, strictly `d.task != q.task & d.ep != q.ep`) and Goal Chain Val (`500` stratified eps, `4,085` segments). Historical fixed-16 `D2 LAM_Base` and `D3-CellReuse` reference values from `exp_d/d6_1` and `exp_d/d6_3` are included for cross-regime context (evaluated on fixed-16 windows).

### 4.1 Combination Held-Out Cross-Task Reuse, Stage Switching & Container Discrimination (D6.3)

| Arm (Unit) | Channel | Grp `SS_DG` W / T1 | Rel `DS_SG` W / T1 | SameStg W | Bal3 `SrcPref` / `GoalPref` | Bal3 `SwScore` / Strict Flip / Rob Flip | In-Carry Sw% | BiB Exact W / T1 | BiB `SameBiB` W / T1 | BiB `SameLocDiffCont` W / T1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LAM_Base` (fix-16) | `z_op_cos` | 94.3% / 97.1% | 56.8% / 62.1% | — | +0.642 / +0.345 | +0.988 / 86.7% / 80.5% | — | 22.4% / — | 24.7% / — | 68.5% / — |
| `D3-CellReuse` (fix-16) | `z_op_cos` | **96.8% / 97.4%** | **63.8% / 67.3%** | — | **+0.741 / +0.450** | **+1.192 / 89.9% / 86.7%** | — | 22.3% / — | 24.0% / — | 71.1% / — |
| `D3-CellReuse` (fix-16) | `router` | 59.1% / 89.5% | 34.5% / 54.4% | — | +0.193 / +0.153 | +0.346 / 81.1% / 58.5% | — | 9.5% / — | 22.4% / 33.9% | 43.3% / — |
| `D8-LAM` (var) | `z_op_cos` | 81.9% / 88.3% | 41.6% / 50.7% | 77.8% | +0.509 / +0.129 | +0.638 / 61.8% / 48.3% | 92.8% | 18.9% / 30.9% | 23.8% / 31.3% | 59.5% / 55.2% |
| `D8-Reuse` (var) | `z_op_cos` | 76.1% / 80.2% | 51.2% / 56.6% | 87.3% | +0.529 / +0.345 | +0.873 / 69.3% / 60.6% | 75.0% | 16.2% / 23.9% | 19.2% / 26.1% | 66.8% / 66.5% |
| `D8-Reuse` (var) | `full_cos` | 81.9% / 85.8% | 60.6% / 65.5% | 87.8% | +0.641 / +0.399 | +1.040 / 79.0% / 72.4% | 90.5% | 19.5% / 34.8% | 23.5% / 37.4% | 69.8% / 59.1% |
| `D8-Reuse` (var) | `router` | **64.6%** / 75.8% | **45.2%** / 53.6% | 81.8% | +0.262 / +0.118 | **+0.380** / 67.3% / 44.6% | 72.8% | **16.3%** / 27.8% | **25.6%** / 33.9% | 45.8% / 47.0% |
| `D8-Aligned` (var) | `z_op_cos` | 74.7% / 78.9% | 50.2% / 57.8% | 86.9% | +0.517 / +0.339 | +0.856 / 68.1% / 60.7% | 74.5% | 16.4% / 25.7% | 20.2% / 27.4% | 65.2% / 63.5% |
| `D8-Aligned` (var) | `full_cos` | 80.8% / 84.9% | 60.7% / 66.4% | 87.4% | +0.615 / +0.381 | +0.996 / 79.0% / 72.1% | 90.5% | 19.3% / 36.1% | 24.4% / 39.1% | 68.6% / 58.7% |
| `D8-Aligned` (var) | `router` | 64.0% / 76.3% | 42.2% / 52.2% | 81.1% | +0.240 / +0.133 | +0.372 / 67.3% / 45.0% | 72.2% | 16.1% / 24.4% | **25.6%** / 32.6% | 48.9% / 53.0% |

*Held-out candidate coverage on Combination (`1,170` eps, `7,972` var-segs): `SS_DG ep cov = 100.0%`, `DS_SG ep cov = 97.9%` (`Non-BiB 100.0%` avg `78.6` eps; `BiB 89.1%` avg `12.0` eps).*

### 4.2 Donor Necessity & Cross-Speed Reuse Gain (`|ΔL| >= 3 s4` vs `|ΔL| <= 1 s4`)

| Arm | Benchmark | `Null R²` | `Self R²` | `Soft R²` | `Top1 R²` | `Shuf R²` | `Soft Gain vs Null` | `Soft Gain vs Shuf` | Cross-Speed Frac | Cross-Speed (`\|ΔL\|≥3`) Gain | Same-Speed (`\|ΔL\|≤1`) Gain | Align Diag Mass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D8-Reuse` | Combination | 0.140 | 0.407 | 0.457 | 0.438 | -0.162 | +0.4015 | +0.7772 | 38.7% | +0.3711 | +0.3816 | — |
| `D8-Aligned` | Combination | 0.138 | 0.454 | **0.482** | **0.469** | -0.024 | **+0.4360** | +0.6323 | 39.0% | **+0.4134** | **+0.4275** | 0.278 |
| `D8-Reuse` | Goal Chain Val | 0.204 | — | 0.582 | 0.561 | -0.164 | +0.5274 | +1.0333 | 37.3% | +0.4878 | +0.4996 | — |
| `D8-Aligned` | Goal Chain Val | 0.203 | — | **0.626** | **0.611** | -0.089 | **+0.5891** | +0.9827 | 36.0% | **+0.5735** | **+0.5712** | — |

### 4.3 Combination D6.1 Fine-Grained Execution Probing & Goal Chain Val Diagnostics

| Arm (Unit) | Combo `full` All-8 `R²` | Combo `full` BiB dyn5 `R²` | Combo `full` BiB XY MAE | Combo `full` `RelMomRes R²` | Combo `full` `PairDiff R²` | Combo `z_op` `PairDiff R²` | Chain `z_op` `xScStg` / `xScBeh` | Chain `z_op` `xObjBeh` | Chain `z_op` `eRank` / `std` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LAM_Base` (fix-16) | 0.564 | 0.717 | 1.766 cm | 0.311 | 0.272 | 0.266 | — | — | — |
| `D3-CellReuse` (fix-16) | **0.677** | **0.770** | **1.484 cm** | 0.236 | 0.238 | 0.042 | — | — | — |
| `D8-LAM` (var) | 0.320 | 0.410 | 2.664 cm | 0.297 | 0.238 | 0.219 | 81.9% / 76.1% | 37.8% | 111.4 / 0.596 |
| `D8-Reuse` (var) | 0.476 | 0.510 | 2.034 cm | **0.341** | **0.313** | 0.125 | **84.2% / 78.8%** | **49.7%** | **116.4 / 0.387** |
| `D8-Aligned` (var) | 0.457 | 0.504 | 2.200 cm | 0.321 | 0.306 | **0.010** | 84.0% / 78.6% | 47.9% | 106.4 / 0.356 |

**Key Offline Diagnostic Takeaways**:
1. **Active-Cell Reuse works cleanly on variable-duration segments**: `D8-Reuse` beats `D8-LAM` across every semantic/execution probe (`Combo RelDS 51.2% vs 41.6%`, `Bal3Sw +0.873 vs +0.638`, `D6.1 All8 0.476 vs 0.320`, `BiB_dyn5 0.510 vs 0.410`, `Chain xObjBeh 49.7% vs 37.8%`), with strong donor necessity (`Soft R² = 0.457 / 0.582` vs `Null = 0.140 / 0.204` and `Shuf = -0.162 / -0.164`). Even the learned **Router channel** improves over fixed-16 `D3-CellReuse` (`Rel DS_SG W: 45.2% vs 34.5%`, `BiB SameBiB: 25.6% vs 22.4%`).
2. **Severe fine-kinematic resolution loss vs fixed-16**: Compressing `28–48` raw frames into one `(32, 768)` vector reduces continuous D6.1 kinematic decodability by **`-0.20 to -0.26 R²`** relative to fixed-16 (`All8: 0.677 -> 0.476`, `BiB_dyn5: 0.770 -> 0.510`, `BiB XY MAE: 1.484 -> 2.034 cm`), while **same-location different-container confusion (`SameLocDiffCont`) remains severe (`59–67%` in `z_op`/`full`, `46–53%` in `router`)**, matching D6.3's fixed-16 finding that visual Reuse still conflates `BiB` with `Non-BiB` targets at identical table coordinates.
3. **`D8-Aligned` improves multi-phase cross-speed prediction (`+0.042` Combo, `+0.086` Chain) at the expense of the single pooled `z_op` vector**: Because the `P=4` `ProgressAlignedTemporalResampler` branch absorbs reuse prediction capacity (`pA = 0.59`), `D8-Aligned`'s single-vector `z_op` has lower `All8 R²` (`0.404 vs 0.411`), collapsed `z_op Within-Task PairDiff R²` (`0.010 vs 0.125`), and lower Chain `z_op` `eRank` (`106.4 vs 116.4`) and `xObjBeh` (`47.9% vs 49.7%`) than `D8-Reuse`.

---

## 5. Phase 2B: Downstream 5% S5 Policy Training (Unmodified `37.54M` `D2CompactPolicy`)

All 6 downstream policies (`3 arms × 2 benchmarks`, `seed=42`, exact `37,539,051` trainable parameters, `Q4x4`, `5% S5`, `H=12`, Uniform sampling, pure Diffusion loss: Combination `20,000` steps, Goal Chain `32,178` steps) **passed Gate 2 (`6/6 PASS=True`)**:

| Benchmark | Arm | Best Step | Best Val Cross MSE10 ↓ | Wrong/Cross ↑ (`≥1.25x`) | NoDemo/Cross ↑ | Grip Sign Acc ↑ | Val `max_w` | Val `sink` ↓ (`≤0.55`) | Peak VRAM | Train Time | Gate 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Combination | `D2 LAM_Base` | 20,000 | 0.02702 | 1.812x | 2.860x | 94.51% | 0.2663 | 0.0021 | 11.5 GiB | 46.9m | PASS |
| Combination | `D3-CellReuse` | 16,000 | **0.02577** | **1.878x** | **3.428x** | 94.71% | 0.2146 | **0.0012** | 11.5 GiB | 72.9m | PASS |
| Combination | `D8-LAM` | 18,000 | 0.02824 | 1.603x | 2.782x | 94.21% | 0.3144 | 0.0080 | 8.6 GiB | 23.0m | PASS |
| Combination | `D8-Reuse` | 18,000 | 0.02669 | 1.771x | 2.964x | 94.61% | 0.2636 | 0.0025 | 8.6 GiB | 22.7m | PASS |
| Combination | `D8-Aligned` | 18,000 | 0.02583 | 1.796x | 2.898x | **94.76%** | 0.3130 | 0.0030 | 8.6 GiB | 22.9m | PASS |
| Goal Chain | `D2 LAM_Base` | 26,810 | 0.02058 | 1.403x | 2.662x | 96.01% | 0.1778 | 0.0029 | 18.5 GiB | 151.5m | PASS |
| Goal Chain | `D3-CellReuse` | 24,129 | 0.01941 | 1.474x | **3.433x** | 96.28% | 0.1834 | **0.0028** | 18.5 GiB | 147.1m | PASS |
| Goal Chain | `D8-LAM` | 26,810 | 0.01960 | **1.475x** | 2.546x | 96.27% | 0.2928 | 0.0104 | 14.2 GiB | 42.6m | PASS |
| Goal Chain | `D8-Reuse` | 32,172 | **0.01934** | 1.450x | 2.576x | **96.31%** | 0.2704 | 0.0048 | 14.2 GiB | 42.6m | PASS |
| Goal Chain | `D8-Aligned` | 26,810 | 0.01970 | 1.467x | 2.631x | 96.23% | 0.2676 | 0.0041 | 14.2 GiB | 37.8m | PASS |

**Critical Offline-to-Online Signal**: Even though `D8-Reuse` achieved a slightly lower Goal Chain `Val Cross MSE10` than `D3-CellReuse` (`0.01934 vs 0.01941`) and `D8-Aligned` nearly matched `D3-CellReuse` on Combination (`0.02583 vs 0.02577`), **every D8 arm showed consistently lower `NoDemo/Cross` demo-reliance (`2.55–2.96x` vs `3.43x` on D3) and sharply higher `val_max_w` (`0.26–0.31` vs `0.18–0.21`)**, indicating that the Reader was peaking on fewer, coarser demo chunks and extracting less closed-loop guidance per step.

---

## 6. Phase 2C: Official MuJoCo Closed-Loop Evaluation (`N = 1,000 + CF + NoDemo`)

All evaluations verified zero/negligible online-vs-cache parity error (`cache_parity_max_diff = 0.0000–0.0011`) and healthy online Reader attention (`mean_sink_mass = 0.0022–0.0076`). Complete statistics are stored in [d8_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/d8_summary.json).

### 6.1 Combination Unseen-10 (`N = 1,000` Default+Shifted, `CF = 200`, `NoDemo = 200`)

| Arm | `N=1,000` SR (%) | Default (500) | Shifted (500) | Post-Grasp `cSR` | `BiB` SR (300) | `BiB` `cSR` | `Non-BiB` SR (700) | `Non-BiB` `cSR` | `CF` (200) | `NoDemo` (200) | Fails: `wp` / `ng` / `wb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D2 LAM_Base` (fix-16) | 38.10% | 36.6% | 39.6% | 42.38% | **21.00%** | **21.80%** | 45.43% | 52.13% | 1.5% | 0.0% | 501 / 101 / 17 |
| `D3-CellReuse` (fix-16) | **44.60%** | **48.2%** | **41.0%** | **47.20%** | 13.33% | 13.47% | **58.00%** | **62.65%** | 1.0% | 0.0% | **485 / 55 / 14** |
| `D8-LAM` (var) | 33.00% | 32.6% | 33.4% | 35.99% | 3.67% | 3.69% | 45.57% | 51.53% | 1.0% | 0.0% | 573 / 83 / 14 |
| `D8-Reuse` (var) | 31.70% | 31.6% | 31.8% | 35.18% | 6.00% | 6.04% | 42.71% | 49.59% | 1.0% | 0.0% | 557 / 99 / 27 |
| `D8-Aligned` (var) | 35.10% | 34.2% | 36.0% | 38.19% | 11.00% | 11.46% | 45.43% | 50.40% | 0.0% | 0.0% | 543 / 81 / 25 |

#### Combination Per-Task Pooled SR (`N = 100` per task)

| Unseen-10 Task | BiB? | `LAM_Base` | `D3-CellReuse` | `D8-LAM` | `D8-Reuse` | `D8-Aligned` |
|---|---|---:|---:|---:|---:|---:|
| `...from_table_center...on_the_cookie_box` | N | 33.0% | 41.0% | 24.0% | 29.0% | 35.0% |
| `...in_the_top_drawer...on_the_plate` | N | 65.0% | 71.0% | 61.0% | 48.0% | 54.0% |
| `...next_to_the_cookie_box...in_the_black_bowl_next_to_the_ramekin` | **Y** | 1.0% | 1.0% | 0.0% | 0.0% | 0.0% |
| `...next_to_the_plate...on_the_stove` | N | 63.0% | 70.0% | 54.0% | 39.0% | 43.0% |
| `...on_the_cookie_box...in_the_black_bowl_on_the_wooden_cabinet` | **Y** | 21.0% | 17.0% | 11.0% | 7.0% | 19.0% |
| `...on_the_cookie_box...on_the_wooden_cabinet` | N | 61.0% | 90.0% | 85.0% | 88.0% | 77.0% |
| `...on_the_plate...in_the_black_bowl_on_the_table_center` | **Y** | 41.0% | 22.0% | 0.0% | 11.0% | 14.0% |
| `...on_the_plate...on_the_table_center` | N | 2.0% | 44.0% | 14.0% | 8.0% | 7.0% |
| `...on_the_stove...on_the_ramekin` | N | 9.0% | 30.0% | 20.0% | 32.0% | 34.0% |
| `...on_the_wooden_cabinet...between_the_plate_and_the_ramekin` | N | 85.0% | 60.0% | 61.0% | 55.0% | 68.0% |

### 6.2 Goal Chain (`N = 1,000` Default+Shifted, `CF = 500`, `NoDemo = 200`)

| Arm | `N=1,000` SR (%) | Default (500) | Shifted (500) | `CF DFR` (500) | `CF Orig` | `NoDemo` (200) | Post-Grasp `cSR` | `s1_to` | `g_nosg` | `s1_reg` | `ng` | `wrong_t` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D2 LAM_Base` (fix-16) | 50.20% | 51.0% | 49.4% | 50.8% | 0.0% | 0.0% | 50.76% | 253 | 199 | 35 | 11 | 0 |
| `D3-CellReuse` (fix-16) | **52.70%** | **53.4%** | **52.0%** | **53.8%** | 0.0% | 0.0% | **53.02%** | **206** | 227 | 30 | **6** | 4 |
| `D8-LAM` (var) | 41.70% | 43.8% | 39.6% | 43.8% | 0.0% | 0.0% | 42.55% | 302 | 230 | 31 | 20 | 0 |
| `D8-Reuse` (var) | 43.10% | 43.0% | 43.2% | 43.2% | 0.0% | 0.0% | 43.45% | 298 | 238 | 24 | 8 | 1 |
| `D8-Aligned` (var) | 38.30% | 36.2% | 40.4% | 38.8% | 0.0% | 0.0% | 38.84% | 282 | 293 | 23 | 14 | 5 |

#### Goal Chain Per-Task Pooled SR (`N = 100` per task) & Test Demo Compression

| Goal Chain Task | Fix Chunks | Var Segs (`±std`) | `LAM_Base` | `D3-CellReuse` | `D8-LAM` | `D8-Reuse` | `D8-Aligned` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `open_middle_drawer ... cream_cheese_on_stove` | 21.0 | 11.9 (±1.4) | 77.0% | 68.0% | 59.0% | **82.0%** | 70.0% |
| `open_top_drawer ... wine_bottle_on_cabinet` | 20.3 | 11.2 (±1.3) | 58.0% | 66.0% | 60.0% | 58.0% | 51.0% |
| `push_plate_to_front ... bowl_on_plate` | 19.9 | 11.0 (±1.4) | 1.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `put_bowl_on_plate ... cream_cheese_in_bowl` | 15.8 | 9.0 (±1.1) | 1.0% | 1.0% | 3.0% | 3.0% | 0.0% |
| `put_bowl_on_cabinet ... cream_cheese_on_plate` | 19.1 | 10.6 (±1.1) | 69.0% | 30.0% | 35.0% | 29.0% | 20.0% |
| `put_cream_cheese_on_plate ... bowl_on_cream_cheese` | 18.5 | 9.4 (±1.0) | 46.0% | 61.0% | 31.0% | 53.0% | 49.0% |
| `put_cream_cheese_on_cabinet ... wine_bottle_in_bowl` | 23.6 | 13.2 (±1.1) | 58.0% | 60.0% | 41.0% | 14.0% | 49.0% |
| `put_wine_bottle_in_front ... bowl_on_stove` | 22.6 | 12.2 (±1.3) | 40.0% | 74.0% | 26.0% | 55.0% | 43.0% |
| `put_wine_bottle_on_rack ... bowl_on_cabinet` | 24.6 | 14.1 (±1.4) | 67.0% | 72.0% | **77.0%** | 54.0% | 22.0% |
| `turn_on_stove ... bowl_on_stove` | 18.3 | 10.4 (±1.1) | 85.0% | 95.0% | 85.0% | 83.0% | 79.0% |

### 6.3 All 5 Core Paired Statistical Comparisons (`N = 1,000`, Exact Two-Sided McNemar & 10,000-Resample 95% Bootstrap CI)

| Core Question | Comparison (`A vs B`) | Benchmark | `SR_A` | `SR_B` | `Δ (pp)` | 95% Bootstrap CI | `n10 / n01` | Exact McNemar `p` | Combo `BiB` / `Non-BiB` `Δ` (`p`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **1. Adaptive unit value** | `D8-LAM` vs `LAM_Base` | Combination | 33.00% | 38.10% | **-5.10** | `[-8.40, -1.80]` | 113 / 164 | **0.0026** | `BiB -17.33 (p<1e-10)` / `NonBiB +0.14 (p=1.0)` |
| **1. Adaptive unit value** | `D8-LAM` vs `LAM_Base` | Goal Chain | 41.70% | 50.20% | **-8.50** | `[-11.90, -5.00]` | 117 / 202 | **2.25e-6** | — |
| **2. Variable Reuse gain** | `D8-Reuse` vs `D8-LAM` | Combination | 31.70% | 33.00% | -1.30 | `[-4.30, +1.70]` | 111 / 124 | 0.4338 | `BiB +2.33 (p=0.248)` / `NonBiB -2.86 (p=0.188)` |
| **2. Variable Reuse gain** | `D8-Reuse` vs `D8-LAM` | Goal Chain | 43.10% | 41.70% | +1.40 | `[-2.00, +4.80]` | 163 / 149 | 0.4618 | — |
| **3. Beat fixed-16 Reuse?** | `D8-Reuse` vs `D3-CellReuse` | Combination | 31.70% | 44.60% | **-12.90** | `[-16.10, -9.60]` | 77 / 206 | **9.42e-15** | `BiB -7.33 (p=0.0016)` / `NonBiB -15.29 (p<1e-10)` |
| **3. Beat fixed-16 Reuse?** | `D8-Reuse` vs `D3-CellReuse` | Goal Chain | 43.10% | 52.70% | **-9.60** | `[-13.10, -6.10]` | 116 / 212 | **1.28e-7** | — |
| **4. Alignment effect** | `D8-Aligned` vs `D8-Reuse` | Combination | 35.10% | 31.70% | **+3.40** | `[+0.40, +6.40]` | 135 / 101 | **0.0315** | `BiB +5.00 (p=0.0315)` / `NonBiB +2.71 (p=0.195)` |
| **4. Alignment effect** | `D8-Aligned` vs `D8-Reuse` | Goal Chain | 38.30% | 43.10% | **-4.80** | `[-8.40, -1.30]` | 136 / 184 | **0.0085** | — |
| *Extra: Aligned vs LAM* | `D8-Aligned` vs `D8-LAM` | Combination | 35.10% | 33.00% | +2.10 | `[-0.90, +5.10]` | 131 / 110 | 0.1975 | `BiB +7.33 (p=4.7e-4)` / `NonBiB -0.14 (p=1.0)` |
| *Extra: Aligned vs D3* | `D8-Aligned` vs `D3-CellReuse` | Combination | 35.10% | 44.60% | **-9.50** | `[-12.70, -6.30]` | 90 / 185 | **1.04e-8** | `BiB -2.33 (p=0.392)` / `NonBiB -12.57 (p<1e-10)` |
| *Extra: Aligned vs D3* | `D8-Aligned` vs `D3-CellReuse` | Goal Chain | 38.30% | 52.70% | **-14.40** | `[-18.10, -10.80]` | 110 / 254 | **3.06e-14** | — |
| *Baseline Reference* | `D3-CellReuse` vs `LAM_Base` | Combination | 44.60% | 38.10% | **+6.50** | `[+3.20, +9.90]` | 186 / 121 | **0.00025** | `BiB -7.67 (p=0.0052)` / `NonBiB +12.57 (p<1e-10)` |
| *Baseline Reference* | `D3-CellReuse` vs `LAM_Base` | Goal Chain | 52.70% | 50.20% | +2.50 | `[-1.10, +6.10]` | 179 / 154 | 0.1884 | — |

### 6.4 Core Question 5: Reuse Increment Interaction (Paired Difference-in-Differences, Variable vs Fixed)

| Benchmark | Subset (`N`) | Variable Reuse Increment | Fixed-16 Reuse Increment (`D3 - LAM_Base`) | Paired DiD (`Var - Fix`) | 95% Bootstrap CI | Two-Sided Boot `p` |
|---|---|---:|---:|---:|---:|---:|
| **Combination** | Overall (`1,000`) | `D8-Reuse - D8-LAM`: `-1.30 pp` | `+6.50 pp` | **`-7.80 pp`** | `[-12.30, -3.30]` | **0.0010** |
| Combination | `BiB` (`300`) | `D8-Reuse - D8-LAM`: `+2.33 pp` | `-7.67 pp` | `+10.00 pp`* | `[+4.00, +16.00]` | 0.0014 |
| Combination | `Non-BiB` (`700`) | `D8-Reuse - D8-LAM`: `-2.86 pp` | `+12.57 pp` | **`-15.43 pp`** | `[-21.14, -9.71]` | **<1e-4** |
| **Combination** | Overall (`1,000`) | `D8-Aligned - D8-LAM`: `+2.10 pp` | `+6.50 pp` | `-4.40 pp` | `[-8.90, +0.00]` | 0.0548 |
| Combination | `BiB` (`300`) | `D8-Aligned - D8-LAM`: `+7.33 pp` | `-7.67 pp` | `+15.00 pp`* | `[+9.00, +21.00]` | <1e-4 |
| Combination | `Non-BiB` (`700`) | `D8-Aligned - D8-LAM`: `-0.14 pp` | `+12.57 pp` | **`-12.71 pp`** | `[-18.29, -7.14]` | **<1e-4** |
| **Goal Chain** | Overall (`1,000`) | `D8-Reuse - D8-LAM`: `+1.40 pp` | `+2.50 pp` | `-1.10 pp` | `[-6.00, +3.80]` | 0.6608 |
| **Goal Chain** | Overall (`1,000`) | `D8-Aligned - D8-LAM`: `-3.40 pp` | `+2.50 pp` | **`-5.90 pp`** | `[-10.90, -0.80]` | **0.0260** |

*\*Positive `BiB` DiD reflects `D8-LAM` starting from a collapsed `3.67%` `BiB` floor (vs `LAM_Base` `21.00%`); in absolute terms, `D8-Reuse` (`6.00%`) and `D8-Aligned` (`11.00%`) still remain below `D3-CellReuse` (`13.33%`) and `LAM_Base` (`21.00%`).*

---

## 7. Mechanistic Root-Cause Analysis

Why did a segmenter that clearly won Phase 0 offline diagnostics (`+8.7 to +13.2 pp` boundary F1, `-5.4 to -11.0 pp` cross-stage mixing, `+28–30 pp` intactness, `+4.9 pp` frozen D3 `Chain xScBeh`) lead to `-5.1 to -14.4 pp` closed-loop regressions across every arm? Four quantitatively verified mechanisms explain the complete empirical pattern:

1. **Temporal-Resolution Bottleneck from Single-Vector `(32, 768)` Compression of `1.4s–2.4s` Segments**:
   - The downstream policy executes `H=12` (`0.6s`) closed-loop action chunks, so it requires sub-second spatial waypoints along the demo trajectory. Fixed-16 chunks (`0.8s` each) match this control timescale (`12.8` chunks/ep on Combo Test-10; `20.4` chunks/ep on Chain Test-10).
   - Under `d42_mid_cap12`, each segment pools `3..12` s4-frames (`0.6s..2.4s`, mean `28.1` raw frames = `1.4s`) into **one single temporal-anchor-pooled `(32, 768)` snapshot**, eliminating `42–45%` of temporal waypoints:
     - On **Combination Test-10**, **`72.7%` of `BiB` release-containing segments are `>= 8 s4-frames` (`32..48` raw frames = `1.6s..2.4s`, mean `8.23 s4 = 32.9` raw frames)** vs `34.0%` on `Non-BiB` (`mean 7.12 s4`) and `3.98 s4` on fixed-16. This directly mirrors Phase 0's `34.8%` Combination Release Recall (outer `margin=4` blackout zone), collapses D6.1 `BiB_dyn5 R²` (`0.770 -> 0.510`) and `BiB XY MAE` (`1.484 -> 2.034 cm`), and cleanly explains why `D8-LAM` matches `LAM_Base` on `Non-BiB` (`45.57% vs 45.43%`) while collapsing `-17.33 pp` on `BiB` (`21.00% -> 3.67%`).
     - On **Goal Chain**, the entire post-Stage-1 Stage-2 phase is compressed from **`6.65` chunks down to `3.56` coarse segments (`53.5%`, mean `29.7` raw frames = `1.49s`/seg)**. Consequently, `D8-Reuse` matches `D3-CellReuse` on Stage-1 completion (`75.3% vs 76.3%`) and counterfactual demo-following (`CF DFR 43.2% == SR 43.1%`), yet suffers **`+92` additional `step1_only_timeout` failures (`206 -> 298`)** because Stage 2 lacks dense intermediate trajectory anchors.

2. **Loss of Wall-Clock Time-to-Index Alignment in the Unmodified Downstream Reader**:
   - By protocol, `D2CompactPolicy` (`37.54M`) was kept unmodified, applying discrete chunk-index positional embeddings `chunk_pos_emb[:, :M]` (`0..M-1`) with no wall-clock timestamp or segment-duration positional encoding.
   - Under fixed-16, chunk index `m` maps linearly to elapsed time (`0.8m` seconds). Under variable-duration segmentation, normalized within-task chunk-index jitter nearly doubles for Combination Grasp (`0.075 vs 0.040`) and rises `+58%` for Goal Chain Stage-2 onset (`0.057 vs 0.036`). This shows up directly in policy diagnostics: every D8 arm exhibits lower `NoDemo/Cross` reliance (`2.55–2.96x` vs `3.43x` on D3) and sharper attention peaking (`mean_max_w 0.21–0.29` vs `0.15–0.21`).

3. **Duration-Induced Fragmentation of `z_op` Cross-Task Geometry Under Variable-Duration Reuse**:
   - In fixed-16 `D3-CellReuse`, all clips share identical duration (`0.8s`), so Active-Cell Reuse aligns `z_op` tightly across tasks (`z_op_cos Grp SS_DG W = 96.8%`, `Rel DS_SG W = 63.8%`, `Bal3 Flip = 89.9%`), yielding `+12.57 pp` closed-loop gain on `Non-BiB`.
   - Under variable-duration `D8-Reuse`, although the learned **Router** improves (`Rel DS_SG W: 45.2% vs 34.5%`), the single pooled `z_op` vector must simultaneously encode `4×`-varying segment durations (`12..48` raw frames) and heterogeneous trajectory spans while predicting a fixed-16 future immediately after segment end. Consequently, `z_op_cos` cross-task alignment drops by `13–21 pp` (`Grp SS_DG W: 76.1%`, `Rel DS_SG W: 51.2%`, `Bal3 Flip: 69.3%`), erasing fixed-16's `+12.57 pp` `Non-BiB` Reuse increment (`DiD = -15.43 pp`).

4. **Interface Capacity Split Explains `D8-Aligned`'s Divergence Between Combination (`+3.40 pp`) and Goal Chain (`-4.80 pp`)**:
   - `D8-Aligned`'s `P=4` canonical progress resampler and monotonic-prior `4×4` soft warping clearly succeeded at its pretraining objective: `pA` rose `0.26 -> 0.59`, `align_diag_mass = 0.28`, and cross-speed Reuse Gain rose `+0.042` (Combo) and `+0.086` (Chain).
   - On **Combination**, where long `1.6s–2.4s` release segments blur descent progression, adding canonical progress embeddings (`tau in [0,1]`) inside `D8SpatialBehaviorEncoder` partially restored descent structure (`z_ctx PairDiff R² 0.367 vs 0.341`, Combo Val MSE10 `0.02583 vs 0.02669`), rescuing **`+3.40 pp` overall (`p = 0.0315`)** and **`+5.00 pp` on `BiB` (`6.0% -> 11.0%`)**.
   - On **Goal Chain**, however, the auxiliary `P=4` progress branch `u_prog_op` is **discarded at the frozen `(32, 768)` downstream interface**. Offloading cross-demo prediction onto `u_prog_op` weakened the single pooled `z_op` vector (`Chain eRank 106.4 vs 116.4`, `xObjBeh 47.9% vs 49.7%`, `z_op PairDiff R² 0.010 vs 0.125`), causing `+55` extra `grasped_no_subgoal` Stage-1 failures (`293 vs 238`) and `-4.80 pp` Chain SR (`p = 0.0085`).

---

## 8. Conclusions & Implications

- **Coarse visual semantic boundaries ≠ optimal control tokens under a fixed-capacity per-segment interface.** Offline boundary F1 and stage purity favor longer (`1.4s–2.4s`) macro-segments, whereas closed-loop `H=12` (`0.6s`) visuomotor control requires sub-second spatial trajectory resolution—especially during precision nested placement (`BiB`) and multi-stage transitions (Goal Chain Stage 2).
- **Variable-duration Reuse should not be conflated with aggressive temporal compression.** If variable-duration segmentation is revisited in future work, three design changes are directly implicated by D8's evidence:
  1. **Duration-proportional token allocation (or multi-phase export)**—e.g., allocating `ceil(L_seg / 4)` sub-phase tokens per segment (or exporting `D8-Aligned`'s `P` progress-aligned tokens instead of pooling a `2.4s` segment to 1 snapshot) so adaptive boundaries eliminate cross-stage mixing *without* sacrificing sub-second control resolution;
  2. **Continuous wall-clock / normalized-progress positional encodings in the downstream Reader** instead of discrete segment indices;
  3. **End-of-episode boundary sensitivity** (removing the `margin=4` s4 blackout near episode end so Combination release transitions are cleanly separated from carry/approach).

---

## 9. Artifact & Code Index

- **Phase 0**: [phase0_gt_audit.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/phase0_gt_audit.py), [segmenters.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/segmenters.py), [phase0_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/phase0_diag.py), [PHASE0_REPORT.md](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/PHASE0_REPORT.md), [phase0_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/phase0/phase0_summary.json), [d42_mid_cap12_all.npz](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/segments/d42_mid_cap12_all.npz)
- **Phase 1**: [model.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/model.py), [data.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/data.py), [pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/pretrain.py), [test_d8_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/tests/test_d8_core.py), pretrain outputs in `exp_d/d8/outputs/pretrain/{d8_lam,d8_reuse,d8_aligned}/seed42/`
- **Phase 2**: [downstream_bank.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/downstream_bank.py), [train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/train_policy.py), [eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/eval_cl.py), [eval_d61_d63_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/eval_d61_d63_diag.py), [analyze_and_report.py](file:///data2/huangxiangyun/project/icl/exp_d/d8/analyze_and_report.py)
- **Aggregated Outputs**: [d8_d61_d63_diag_seed42.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/diagnostics/d8_d61_d63_diag_seed42.json), [d8_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8/outputs/d8_summary.json), [REPORT.md](file:///data2/huangxiangyun/project/icl/exp_d/d8/REPORT.md)

# D13.3 — Unified Encoder with Full In-Domain Reuse Pools: Final Report

> **Seed & Scope**: `seed=42`, single new encoder variant (`D13.3`), zero hyperparameter sweeping, no CF or NoDemo closed-loop runs. All historical and D13.2 baselines are strictly reused under identical evaluation protocols.
> **Simulator Parity**: LIBERO MuJoCo (`H_pred=16, H_exec=12`, 5% S5 `D2CompactPolicy` 37.54M, `N=1,000` each) | RoboLab `isaacsim-6.0.1.0.dist-info` / `isaaclab-3.0.0b2.post1.dist-info` (PathTracing `spp=2, maxBounces=2` + OptiX Denoiser; `DroidCompactPolicy` 38.47M, D13 300 demos, Sim `N=480` + Real→Sim `N=160`).
> **Pretraining Protocol**: Directly branched from D13.2 shared Stage-1 4K checkpoint (`stage1_4000.pt`, frozen 4K Anchor `E0` `sha256=71c9e561ee9ab9ab`, per-domain `target_y_rms`: LIBERO `0.734011` / DROID `0.788586`). Stage 2 executes `14,000` optimizer updates at effective `B=512` (`Microbatch 1: 256 LIBERO [176 Chain + 80 Combo]` + `Microbatch 2: 256 DROID`), strictly per-domain losses & batch stats (`InfoNCE`, `VICReg`, `L_reg`, 2D spatial detrend, `255`-candidate `CellReuse` `K=16`), `L_total = 0.5 * L_LIBERO + 0.5 * L_DROID`, mapped via `virtual_step = 4000 + 2 * stage2_step` (`4K*256 + 14K*512 = 8.192M` clips, exact exposure match to D13.2-A).

---

## 1. Eleven-Model Unified Closed-Loop Main Table

| Model | LIBERO Combo (`N=1000`, Def/Shf) | LIBERO Chain (`N=1000`, Def/Shf) | Chain `S1 / S2\|S1` | RoboLab Sim (`N=480`, Def/Shf) | **3-Sim Macro Avg** | **2-Env Bal Avg** | RoboLab Real→Sim (`N=160`, Supp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | **36.30%** (35.4/37.2) | **40.60%** (40.6/40.6) | 68.4% / 59.4% | **41.67%** (65.4/17.9) | **39.52%** | 40.06% | 6.88% |
| **LAM_Base (LIBERO-only)** | **38.10%** (36.6/39.6) | **50.20%** (51.0/49.4) | 79.0% / 63.5% | **36.04%** (51.2/20.8) | **41.45%** | 40.09% | 12.50% |
| **D3-CellReuse (LIBERO-only)** | **44.60%** (48.2/41.0) | **52.70%** (53.4/52.0) | 76.7% / 68.7% | **42.71%** (67.1/18.3) | **46.67%** | 45.68% | 11.25% |
| **D13-LAM (LIBERO+DROID30K)** | **33.20%** (33.8/32.6) | **43.50%** (42.4/44.6) | 74.1% / 58.7% | **38.12%** (58.3/17.9) | **38.27%** | 38.23% | 10.62% |
| **D13-Reuse (LIBERO+DROID30K)** | **39.90%** (41.2/38.6) | **46.50%** (48.0/45.0) | 75.9% / 61.3% | **36.25%** (51.7/20.8) | **40.88%** | 39.73% | 13.12% |
| **D13.2-LAM (Mixed 32K, Pure LAM)** | **36.80%** (34.2/39.4) | **36.20%** (35.6/36.8) | 64.9% / 55.8% | **33.96%** (50.4/17.5) | **35.65%** | 35.23% | 9.38% |
| **D13.2-A (Mixed, Same-Dom Reuse, E0 Native)** | **44.00%** (43.0/45.0) | **44.50%** (47.4/41.6) | 76.1% / 58.5% | **47.50%** (70.8/24.2) | **45.33%** | 45.88% | 8.12% |
| **D13.2-B (Mixed, Global Reuse, E0 Native)** | **40.60%** (40.2/41.0) | **46.60%** (49.4/43.8) | 75.0% / 62.1% | **43.33%** (67.1/19.6) | **43.51%** | 43.47% | 6.88% |
| **D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)** | **40.50%** (41.6/39.4) | **41.00%** (42.4/39.6) | 72.4% / 56.6% | **41.88%** (64.2/19.6) | **41.13%** | 41.31% | 9.38% |
| **D13.2-D (Mixed, Global Reuse, DINO Top-2+6)** | **41.50%** (41.4/41.6) | **50.00%** (53.2/46.8) | 78.3% / 63.9% | **40.62%** (61.7/19.6) | **44.04%** | 43.19% | 11.25% |
| **D13.3 (Split-Domain Full-Pool Reuse, E0 Native)** | **38.10%** (38.2/38.0) | **46.40%** (47.6/45.2) | 74.9% / 62.0% | **41.25%** (64.2/18.3) | **41.92%** | 41.75% | 10.00% |

### 1.1 Planned Paired Contrasts (Bootstrap 95% CI, Exact McNemar `p`, BH-FDR `q`)

| Contrast | LIBERO Combo (`N=1000`) | LIBERO Chain (`N=1000`) | RoboLab Sim (`N=480`) | **3-Sim Macro Δ** | RoboLab Real→Sim (`N=160`, Clustered) |
|---|---|---|---|---|---|
| **D13.3 − D13.2-A (Full-Pool Fix)** | `-5.90 pp` (`[-9.0, -2.8]`, p=0.0003, q=0.0017) | `+1.90 pp` (`[-1.5, 5.3]`, p=0.3043, q=0.3803) | `-6.25 pp` (`[-10.63, -2.08]`, p=0.0059, q=0.0295) | `-3.42 pp` (`[-5.5, -1.3]`, p=0.0014) | `+1.88 pp` (ep p=0.6072; epID-cl `[-2.31, 6.82]`, p=0.5983; tp-cl p=0.6324) |
| **D13.3 − D3-CellReuse (vs Single-Dom)** | `-6.50 pp` (`[-9.9, -3.1]`, p=0.0003, q=0.0017) | `-6.30 pp` (`[-9.7, -2.9]`, p=0.0004, q=0.0013) | `-1.46 pp` (`[-5.42, 2.29]`, p=0.5203, q=0.6504) | `-4.75 pp` (`[-6.8, -2.63]`, p=0.0000) | `-1.25 pp` (ep p=0.7905; epID-cl `[-6.67, 3.4]`, p=0.8102; tp-cl p=0.8049) |
| **D13.3 − D13.2-D (vs Global DINO)** | `-3.40 pp` (`[-6.6, -0.1]`, p=0.0484, q=0.1613) | `-3.60 pp` (`[-6.9, -0.3]`, p=0.0404, q=0.0733) | `+0.62 pp` (`[-3.33, 4.58]`, p=0.8376, q=0.9219) | `-2.12 pp` (`[-4.16, -0.03]`, p=0.0478) | `-1.25 pp` (ep p=0.7539; epID-cl `[-5.84, 3.27]`, p=0.8004; tp-cl p=0.7839) |
| **D13.3 − D13.2-B (vs Global E0)** | `-2.50 pp` (`[-5.6, 0.6]`, p=0.1296, q=0.2593) | `-0.20 pp` (`[-3.7, 3.4]`, p=0.9558, q=1.0000) | `-2.08 pp` (`[-6.25, 1.88]`, p=0.3584, q=0.5120) | `-1.59 pp` (`[-3.64, 0.46]`, p=0.1306) | `+3.12 pp` (ep p=0.1797; epID-cl `[0.0, 6.29]`, p=0.1258; tp-cl p=0.1278) |
| **D13.3 − D13.2-LAM (Reuse Gain)** | `+1.30 pp` (`[-1.7, 4.3]`, p=0.4279, q=0.5348) | `+10.20 pp` (`[6.7, 13.7]`, p=0.0000, q=0.0000) | `+7.29 pp` (`[3.33, 11.25]`, p=0.0007, q=0.0073) | `+6.26 pp` (`[4.2, 8.27]`, p=0.0000) | `+0.63 pp` (ep p=1.0000; epID-cl `[-3.38, 4.86]`, p=1.0000; tp-cl p=1.0000) |
| **D13.3 − D13-Reuse (vs Orig D13)** | `-1.80 pp` (`[-5.1, 1.5]`, p=0.3097, q=0.4731) | `-0.10 pp` (`[-3.8, 3.7]`, p=1.0000, q=1.0000) | `+5.00 pp` (`[0.62, 9.38]`, p=0.0338, q=0.0676) | `+1.03 pp` (`[-1.19, 3.23]`, p=0.3542) | `-3.12 pp` (ep p=0.2668; epID-cl `[-7.91, 0.69]`, p=0.2862; tp-cl p=0.3160) |
| **D13.3 − LAM_Base** | `+0.00 pp` (`[-3.4, 3.5]`, p=1.0000, q=1.0000) | `-3.80 pp` (`[-7.3, -0.1]`, p=0.0440, q=0.0733) | `+5.21 pp` (`[1.04, 9.38]`, p=0.0165, q=0.0550) | `+0.47 pp` (`[-1.65, 2.59]`, p=0.6698) | `-2.50 pp` (ep p=0.3877; epID-cl `[-6.32, 1.17]`, p=0.3634; tp-cl p=0.3599) |
| **D13.3 − Pure DINO 1.25Hz** | `+1.80 pp` (`[-1.6, 5.2]`, p=0.3311, q=0.4731) | `+5.80 pp` (`[2.3, 9.2]`, p=0.0012, q=0.0029) | `-0.42 pp` (`[-4.58, 3.75]`, p=0.9219, q=0.9219) | `+2.39 pp` (`[0.29, 4.49]`, p=0.0268) | `+3.12 pp` (ep p=0.3018; epID-cl `[-2.11, 8.39]`, p=0.3689; tp-cl p=0.3669) |
| **D13.2-A − D3-CellReuse (Ref)** | `-0.60 pp` (`[-4.0, 2.8]`, p=0.7721, q=0.8579) | `-8.20 pp` (`[-11.8, -4.6]`, p=0.0000, q=0.0001) | `+4.79 pp` (`[0.83, 8.75]`, p=0.0220, q=0.0550) | `-1.34 pp` (`[-3.39, 0.76]`, p=0.2200) | `-3.12 pp` (ep p=0.3323; epID-cl `[-8.98, 1.52]`, p=0.3370; tp-cl p=0.3661) |
| **D13.2-D − D3-CellReuse (Ref)** | `-3.10 pp` (`[-6.4, 0.3]`, p=0.0774, q=0.1936) | `-2.70 pp` (`[-6.1, 0.7]`, p=0.1377, q=0.1967) | `-2.08 pp` (`[-5.83, 1.87]`, p=0.3481, q=0.5120) | `-2.63 pp` (`[-4.67, -0.6]`, p=0.0104) | `+0.00 pp` (ep p=1.0000; epID-cl `[-7.43, 6.33]`, p=1.0000; tp-cl p=1.0000) |

---

## 2. Phase 0: Training-Free Diagnostics

### 2.1 Audit of D13.2-A Batch Statistics Scope & Same-Domain Candidate Mask

Code and numerical audit of frozen `D13.2-A` (averaged across 8 held-out `B=256` batches) reveals four concrete mixed-batch pathologies that `D13.3` removes:

| Metric / Loss Component | D13.2-A Mixed `B=256` (`128L+128D`) | Pure LIBERO `B=256` (`176Ch+80Co`) | Pure DROID `B=256` | Mechanism / Impact |
|---|---:|---:|---:|---|
| Valid in-domain donor clips / cells | 127.0 / 1016 | 255.0 / 2040 | 255.0 / 2040 | Halved in-domain pool in D13.2-A (zero ep/domain leak) |
| `detrend_2d_spatial_position` rel shift (LIBERO) | **22.4%** (Top-1 flip **37.3%**) | 0.0% | 0.0% | Mixed pooling BEFORE same-domain mask skews LIBERO spatial means |
| `L_reg` VICReg `reg_var` / `reg_total` | 0.00001 / 0.00334 | 0.00000 / 0.00428 | **0.02825 / 0.06126** | Between-domain var (4.8% `z_op`, 6.3% `z_ctx`) masks DROID under-std (`min=0.385`) |
| `L_lam` End-State InfoNCE (`lam_end_nce`) | 1.1514 | **1.3563** | 1.1352 | Mixed batch dilutes 128/255 negatives with easy cross-domain clips |
| `L_lam` Future Loss / `xDom` neg prob | 1.0299 (xDom prob 23.2%) | 0.8293 | 1.4332 | Mixed `dz_rms` (0.582 vs L 0.647 / D 0.499) & xDom negatives |
| `L_lam` TCN InfoNCE / `ds_rms` | 0.4251 / 0.700 | 0.4262 / 0.747 | 0.4659 / 0.646 | Per-domain TCN negatives & `ds_rms` scaling |

### 2.2 Frozen D13.2-A Pure-LIBERO In-Domain Pool Size Sweep (`M={127, 255, 511}`, `K=16`)

Identical held-out LIBERO validation queries (`480` clips = `120` Combo + `120` Chain Stage 1 + `120` Chain Transition + `120` Chain Stage 2, `3,840` active cells), pure-LIBERO donor pools matched to `176:80` Chain:Combo, averaged over 8 independent pool draws with strict `ep_donor != ep_query`:

| Query Stratum | `M=127` `R²` / `GainNull` / `Compat` / `H` | `M=255` `R²` / `GainNull` / `Compat` / `H` | `M=511` `R²` / `GainNull` / `Compat` / `H` | `Δ(255−127)` `R²` / `Gain` / `Compat` / `SamePhase` |
|---|---:|---:|---:|---:|
| **All Queries** | 0.5351 / +0.3607 / 67.6% / 2.735 | 0.5393 / +0.3660 / 70.5% / 2.749 | 0.5385 / +0.3651 / 73.1% / 2.759 | `+0.0042` / `+0.0053` / `+3.0pp` / `+2.5pp` |
| Combo | 0.5274 / +0.3342 / 66.9% / 2.739 | 0.5312 / +0.3386 / 68.9% / 2.752 | 0.5327 / +0.3405 / 71.4% / 2.761 | `+0.0037` / `+0.0045` / `+2.0pp` / `+3.2pp` |
| Chain Stage 1 | 0.5486 / +0.3750 / 60.3% / 2.733 | 0.5532 / +0.3810 / 62.6% / 2.748 | 0.5522 / +0.3796 / 64.2% / 2.758 | `+0.0046` / `+0.0060` / `+2.3pp` / `+0.3pp` |
| **Chain Transition** | 0.5246 / +0.4260 / 68.9% / 2.726 | 0.5303 / +0.4334 / 75.2% / 2.743 | 0.5274 / +0.4298 / 79.5% / 2.757 | `+0.0056` / `+0.0074` / `+6.3pp` / `+4.6pp` |
| Chain Stage 2 | 0.5250 / +0.3078 / 74.3% / 2.742 | 0.5277 / +0.3111 / 75.5% / 2.752 | 0.5271 / +0.3106 / 77.3% / 2.760 | `+0.0027` / `+0.0033` / `+1.2pp` / `+2.0pp` |

### 2.3 D13.2-A vs D3 Goal Chain Diagnosis (Locating the `-8.20 pp` Gap)

- **Overall**: `D13.2-A = 44.50%` vs `D3 = 52.70%` (`Δ = -8.20 pp`, 95% CI `[-11.8, -4.7]`, McNemar `p=0.000011`; Default `-6.00 pp`, Shifted `-10.40 pp`).
- **Step-1 vs Step-2 Decomposition**: Step-1 Ever is nearly tied (`76.1%` vs `76.7%`, `Δ = -0.60 pp`, p=0.7592), while on paired `both_step1` episodes (`N=631`), `D13.2-A` drops **`-5.71 pp`** (`62.4%` vs `68.2%`, 95% CI `[-9.98, -1.43]`, p=0.0118), with selection bias accounting for `-4.52 pp` of the raw `-10.23 pp` `S2|S1` difference.
- **Failure Transition (`D3=success -> D13.2-A=fail`, `N=212` lost vs `130` gained)**: `{'grasped_no_subgoal': 90, 'step1_regressed': 12, 'step1_only_timeout': 103, 'never_grasped_or_approach_fail': 7}` (net `s1_only_timeout` increases `+78`: `206 -> 284`).

**Instrumented Deterministic Replay — Step-1 Completion Time, Remaining Time & `s1_only_timeout` Decomposition (`N=1,000`):**

- Replay parity vs official CSV: `D3 = 78.10%` (`SR=51.80%`), `D13.2-A = 79.40%` (`SR=45.30%`).
- **Step-1 completion time (`both_step1`, `N=642`)**: `D3 mean = 113.5` steps (`rem = 436.5`) vs `D13.2-A mean = 113.6` steps (`rem = 436.4`), `Δstep1(A−D3) = +0.1` steps (median `+0.0`).
- **`s1_only_timeout` physical sub-types**:
  - `D3` (`N=247`): `{'stalled_no_s2_contact': 165, 's2_touched_no_grasp_or_drop': 78, 'late_step1_low_budget': 4}` (median post-S1 S2-obj disp `0.015m`, rem `<180` steps: `1.6%`, rem `≥250` steps: `97.6%`).
  - `D13.2-A` (`N=278`): `{'stalled_no_s2_contact': 195, 's2_touched_no_grasp_or_drop': 80, 'late_step1_low_budget': 3}` (median post-S1 S2-obj disp `0.010m`, rem `<180` steps: `1.1%`, rem `≥250` steps: `98.9%`).
  - **Specifically on episodes where D3 succeeded but D13.2-A hit `s1_only_timeout` (`N=87`)**: D13.2-A mean Step-1 time `138.3` (vs D3 `132.6`), median remaining time `406.0` steps, sub-types: `{'stalled_no_s2_contact': 59, 's2_touched_no_grasp_or_drop': 27, 'late_step1_low_budget': 1}`.

| Remaining Time Bin after Step 1 | D3 `N` / `P(Step2\|bin)` | D13.2-A `N` / `P(Step2\|bin)` |
|---|---:|---:|
| `rem_0_150` | 3 / 0.0% | 3 / 0.0% |
| `rem_150_250` | 4 / 25.0% | 1 / 0.0% |
| `rem_250_350` | 6 / 33.3% | 13 / 23.1% |
| `rem_350_551` | 770 / 66.9% | 745 / 60.4% |

---

## 3. Phase 1: Split-Domain Full-Batch Pretraining Health

- **Exposure & Coverage Parity**: `4,096,000` LIBERO clips (`2,816,000` Chain + `1,280,000` Combo = `15.418` epochs, `1.0000×` D3 16K) + `4,096,000` DROID clips (`6.224` epochs) = `8,192,000` total clips (**exact match** to D13.2-A `8,192,000`). Unique episode coverage: Chain `100.0%`, Combo `100.0%`, DROID `100.0%`.
- **State Restoration & Schedule Verification**: Restored `163` AdamW states and `165` EMA shadows from `stage1_4000.pt` (`E0 sha256=71c9e561ee9ab9ab`, `LR0=1.969400e-04`, compound 2-step EMA asymptotic decay `0.998001`, internal EMA `0.992016`). Anchor calibration `lambda_anchor = 0.31171`.
- **Final Step (`s2=14,000`, `v=32,000`)**: `||g_L||=0.1889`, `||g_D||=0.0801` (ratio `0.42`, `cos=+0.001`); M=255 Val Reuse `R²`: LIBERO `0.5562` (`Gain=+0.3161`, `H=2.732`, `effPool=0.941`), DROID `0.1274` (`Gain=+0.0701`, `H=2.765`).

| Milestone (`s2` / `v_step`) | Val LAM (L / D) | `||g_D||/||g_L||` (`cos`) | Pooled `z_op` `std / EV / SV / aniso` | LIBERO M255 `R²` (`Gain`) | DROID M255 `R²` (`Gain`) | Active `cam0` (L / D) |
|---|---:|---:|---:|---:|---:|---:|
| `1000` / `6000` | 2.386 / 2.336 | 0.68 (+0.065) | 0.655 / 71.4 / 212.9 / 0.659 | 0.2949 (+0.1769) | 0.0674 (+0.0324) | 29.4% / 5.5% |
| `2000` / `8000` | 2.642 / 2.362 | 0.47 (+0.102) | 0.651 / 81.2 / 224.5 / 0.599 | 0.4119 (+0.2392) | 0.0942 (+0.0485) | 29.4% / 5.5% |
| `4000` / `12000` | 2.811 / 2.453 | 0.43 (-0.011) | 0.642 / 105.4 / 251.2 / 0.464 | 0.4852 (+0.2717) | 0.1123 (+0.0601) | 29.4% / 5.5% |
| `6000` / `16000` | 2.829 / 2.483 | 0.61 (+0.007) | 0.663 / 120.8 / 265.6 / 0.393 | 0.5220 (+0.2934) | 0.1197 (+0.0650) | 29.4% / 5.5% |
| `8000` / `20000` | 2.782 / 2.510 | 0.54 (+0.029) | 0.672 / 128.6 / 272.7 / 0.354 | 0.5399 (+0.3046) | 0.1237 (+0.0676) | 29.4% / 5.5% |
| `10000` / `24000` | 2.643 / 2.481 | 0.64 (+0.018) | 0.675 / 131.7 / 276.0 / 0.334 | 0.5507 (+0.3121) | 0.1256 (+0.0688) | 29.4% / 5.5% |
| `12000` / `28000` | 2.502 / 2.450 | 0.46 (+0.014) | 0.675 / 132.5 / 277.2 / 0.325 | 0.5545 (+0.3145) | 0.1269 (+0.0697) | 29.4% / 5.5% |
| `14000` / `32000` | 2.349 / 2.442 | 0.42 (+0.001) | 0.675 / 132.1 / 277.1 / 0.323 | 0.5562 (+0.3161) | 0.1274 (+0.0701) | 29.4% / 5.5% |

---

## 4. Phase 2: Frozen Representation & Reuse Diagnostics

### 4.1 Dual-Domain Representation Health (Pre-Gate vs Post-Gate)

| Model | LIBERO `z_op` Pre `EV/SV/aniso` | LIBERO `z_op` Post `EV/SV/aniso` | DROID `z_op` Pre `EV/SV/aniso` | DROID `z_op` Post `EV/SV/aniso` |
|---|---:|---:|---:|---:|
| **D3-Reuse** | 152.4 / 290.1 / 0.273 | 113.6 / 273.2 / 0.075 | 126.2 / 285.1 / 0.600 | 28.5 / 250.9 / 0.299 |
| **D13.2-LAM** | 77.0 / 225.7 / 0.512 | 77.0 / 225.7 / 0.512 | 48.3 / 169.9 / 0.794 | 48.3 / 169.9 / 0.794 |
| **D13.2-A** | 135.9 / 272.2 / 0.295 | 90.8 / 251.0 / 0.086 | 78.6 / 229.6 / 0.579 | 45.5 / 209.3 / 0.190 |
| **D13.2-B** | 135.1 / 271.1 / 0.303 | 88.3 / 249.8 / 0.090 | 74.5 / 227.9 / 0.564 | 49.8 / 210.1 / 0.173 |
| **D13.2-D** | 122.6 / 265.1 / 0.347 | 64.6 / 233.3 / 0.144 | 69.2 / 222.5 / 0.647 | 29.3 / 198.2 / 0.183 |
| **D13.3** | 130.3 / 269.5 / 0.281 | 90.9 / 249.4 / 0.080 | 71.5 / 224.0 / 0.609 | 36.1 / 200.6 / 0.215 |

### 4.2 LIBERO D6.1, D6.3 SwitchScore & Chain SameBG Stage Margin

| Model | D6.1 `UT_all8` (Pre / Post) | D6.1 `BiB_dxy MAE` (Pre / Post) | D6.3 `SwitchScore` (Pre / Post) | **Chain SameBG Margin (Pre / Post)** | Chain `xPos mAP / R@1` (Post) |
|---|---:|---:|---:|---:|---:|
| **D3-Reuse** | 0.6533 / 0.6318 | 1.40 / 1.67 cm | 1.1384 / 0.7292 | 0.1051 / **0.0486** | 33.22% / 72.60% |
| **D13.2-LAM** | 0.5380 / 0.5380 | 1.71 / 1.71 cm | 1.0255 / 1.0255 | 0.0664 / **0.0664** | 30.11% / 72.60% |
| **D13.2-A** | 0.6773 / 0.6155 | 1.41 / 1.85 cm | 1.0335 / 0.7612 | 0.0869 / **0.0404** | 32.57% / 70.50% |
| **D13.2-B** | 0.6672 / 0.6182 | 1.33 / 1.72 cm | 1.0331 / 0.7511 | 0.0861 / **0.0407** | 32.65% / 69.60% |
| **D13.2-D** | 0.6783 / 0.6040 | 1.42 / 1.77 cm | 1.0273 / 0.7675 | 0.0860 / **0.0703** | 31.88% / 62.10% |
| **D13.3** | 0.6564 / 0.6157 | 1.54 / 1.66 cm | 1.0294 / 0.7684 | 0.0959 / **0.0461** | 33.24% / 71.20% |

### 4.3 Post-Training Pool-Size Compatibility & Predictive Gain (`M=255` Native vs `M=127`)

| Model | All Queries `M=255` `R² / Gain / Compat / SamePhase` | Combo `M=255` `R² / Compat` | Chain S1 `M=255` `R² / Compat` | **Chain Trans `M=255` `R² / Gain / Compat / SamePhase`** | Chain S2 `M=255` `R² / Compat` |
|---|---:|---:|---:|---:|---:|
| **D3-Reuse** | 0.4831 / +0.3412 / 77.5% / 49.5% | 0.4738 / 76.6% | 0.4834 / 69.1% | **0.4646 / +0.3812 / 81.6% / 47.8%** | 0.4925 / 82.6% |
| **D13.2-A** | 0.5393 / +0.3660 / 70.5% / 38.9% | 0.5312 / 68.9% | 0.5532 / 62.6% | **0.5303 / +0.4334 / 75.2% / 39.6%** | 0.5277 / 75.5% |
| **D13.3** | 0.5329 / +0.3796 / 74.3% / 46.1% | 0.5220 / 72.1% | 0.5463 / 66.3% | **0.5263 / +0.4537 / 80.3% / 45.6%** | 0.5220 / 78.5% |

### 4.4 RoboLab Static Object/Target, Stage, Motion & Cross-Domain Retrieval Probes

| Model | RL `z_op` `EV/SV` | Full Obj-CF / Tgt-CF | `z_op` Obj-CF / Tgt-CF | Stage F1 (Full/`z_op`) | Motion `all12 R²` (Full/`z_op`) | XDom Stage `L→R / R→L` | XDom `vz` Corr `L→R / R→L` | DROID ZW `R@1 / R@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **D3-Reuse** | 15.5 / 207.0 | 99.2% / 86.0% | 95.0% / 80.7% | 0.625 / 0.509 | 0.814 / 0.725 | 24.5% / 48.3% | +0.307 / -0.063 | 1.95% / 10.55% |
| **D13.2-LAM** | 35.5 / 153.3 | 93.2% / 71.4% | 89.0% / 69.0% | 0.577 / 0.502 | 0.771 / 0.710 | 20.2% / 22.8% | +0.246 / +0.136 | 2.73% / 10.94% |
| **D13.2-A** | 27.0 / 186.8 | 98.0% / 77.5% | 88.2% / 71.1% | 0.599 / 0.488 | 0.818 / 0.739 | 12.9% / 15.9% | +0.417 / +0.132 | 0.39% / 3.91% |
| **D13.2-B** | 28.4 / 186.2 | 97.6% / 76.9% | 88.4% / 70.2% | 0.611 / 0.498 | 0.824 / 0.746 | 10.2% / 8.8% | +0.093 / +0.207 | 0.78% / 3.91% |
| **D13.2-D** | 26.0 / 179.3 | 97.9% / 77.6% | 88.3% / 71.1% | 0.612 / 0.470 | 0.836 / 0.768 | 20.5% / 11.5% | +0.414 / +0.430 | 0.00% / 0.39% |
| **D13.3** | 23.1 / 181.1 | 97.4% / 77.5% | 88.8% / 71.1% | 0.614 / 0.514 | 0.816 / 0.727 | 14.6% / 12.3% | +0.306 / +0.188 | 0.39% / 3.91% |

---

## 5. Detailed Downstream Closed-Loop Breakdown

### 5.1 LIBERO Goal Chain Paired `both_step1` Decomposition (Step 1 vs Step 2 Transition)

| Contrast (`A − B`) | Overall `ΔSR` (`p`) | Step-1 `ΔS1` (`p`) | `both_step1` `N` | Only-A S1 / Only-B S1 | `both_step1` `A / B` (`ΔStep2`, 95% CI, McNemar `p`) |
|---|---:|---:|---:|---:|---:|
| **D13.3 − D13.2-A (Full-Pool Fix)** | `+1.90 pp` (p=0.3043) | `-1.20 pp` (p=0.4740) | 637 | 112 / 124 | 64.2% / 59.8% (`+4.40 pp`, `[0.16, 8.63]`, p=0.0486) |
| **D13.3 − D3-CellReuse (vs Single-Dom)** | `-6.30 pp` (p=0.0004) | `-1.80 pp` (p=0.3097) | 618 | 131 / 149 | 68.3% / 69.3% (`-0.97 pp`, `[-5.02, 3.07]`, p=0.6981) |
| **D13.3 − D13.2-D (vs Global DINO)** | `-3.60 pp` (p=0.0404) | `-3.40 pp` (p=0.0308) | 649 | 100 / 134 | 64.4% / 64.6% (`-0.15 pp`, `[-4.01, 3.85]`, p=1.0000) |
| **D13.3 − D13.2-LAM (Reuse Gain)** | `+10.20 pp` (p=0.0000) | `+10.00 pp` (p=0.0000) | 551 | 198 / 98 | 64.1% / 55.9% (`+8.17 pp`, `[3.63, 12.7]`, p=0.0005) |
| **D13.2-A − D3-CellReuse (Ref)** | `-8.20 pp` (p=0.0000) | `-0.60 pp` (p=0.7592) | 631 | 130 / 136 | 62.4% / 68.2% (`-5.71 pp`, `[-9.98, -1.43]`, p=0.0118) |

**Goal Chain 3-Way Instrumented Timing & `s1_only_timeout` Comparison (`D3` vs `D13.2-A` vs `D13.3`):**

| Model | Step-1 Mean / Med Step | Rem Time Mean | `s1_only_timeout` `N` | `s1_only_timeout` Subtypes |
|---|---:|---:|---:|---|
| **D3-Reuse** | 115.3 / 119.0 | 434.7 | 247 | `{'stalled_no_s2_contact': 165, 's2_touched_no_grasp_or_drop': 78, 'late_step1_low_budget': 4}` |
| **D13.2-A** | 114.1 / 116.0 | 435.9 | 278 | `{'stalled_no_s2_contact': 195, 's2_touched_no_grasp_or_drop': 80, 'late_step1_low_budget': 3}` |
| **D13.3** | 115.0 / 119.0 | 435.0 | 239 | `{'s2_touched_no_grasp_or_drop': 79, 'stalled_no_s2_contact': 158, 'late_step1_low_budget': 2}` |

### 5.2 Per-Task LIBERO Goal Chain (`N=100/task`, Def+Shf)

| Chain Task | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` | `D13.3 − D3` |
|---|---:|---:|---:|---:|---:|---:|
| `open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove` | 68.0% | 73.0% | 81.0% | **80.0%** | `+7.0 pp` | `+12.0 pp` |
| `open_the_top_drawer_and_then_put_the_wine_bottle_on_top_of_the_cabinet` | 66.0% | 57.0% | 73.0% | **54.0%** | `-3.0 pp` | `-12.0 pp` |
| `push_the_plate_to_the_front_of_the_stove_and_then_put_the_bowl_on_the_plate` | 0.0% | 0.0% | 3.0% | **0.0%** | `+0.0 pp` | `+0.0 pp` |
| `put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl` | 1.0% | 4.0% | 1.0% | **0.0%** | `-4.0 pp` | `-1.0 pp` |
| `put_the_bowl_on_top_of_the_cabinet_and_then_put_the_cream_cheese_on_the_plate` | 30.0% | 48.0% | 18.0% | **23.0%** | `-25.0 pp` | `-7.0 pp` |
| `put_the_cream_cheese_on_the_plate_and_then_put_the_bowl_on_the_cream_cheese` | 61.0% | 48.0% | 58.0% | **70.0%** | `+22.0 pp` | `+9.0 pp` |
| `put_the_cream_cheese_on_top_of_the_cabinet_and_then_put_the_wine_bottle_in_the_bowl` | 60.0% | 23.0% | 65.0% | **68.0%** | `+45.0 pp` | `+8.0 pp` |
| `put_the_wine_bottle_in_front_of_the_stove_and_then_put_the_bowl_on_the_stove` | 74.0% | 49.0% | 50.0% | **38.0%** | `-11.0 pp` | `-36.0 pp` |
| `put_the_wine_bottle_on_the_rack_and_then_put_the_bowl_on_top_of_the_cabinet` | 72.0% | 61.0% | 56.0% | **44.0%** | `-17.0 pp` | `-28.0 pp` |
| `turn_on_the_stove_and_then_put_the_bowl_on_the_stove` | 95.0% | 82.0% | 95.0% | **87.0%** | `+5.0 pp` | `-8.0 pp` |

### 5.3 Per-Task LIBERO Combination Unseen-10 (`N=100/task`, Def+Shf)

| Combination Task | BiB | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` | `D13.3 − D3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | No | 41.0% | 56.0% | 33.0% | **34.0%** | `-22.0 pp` | `-7.0 pp` |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | No | 71.0% | 51.0% | 54.0% | **72.0%** | `+21.0 pp` | `+1.0 pp` |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | Yes | 1.0% | 0.0% | 0.0% | **0.0%** | `+0.0 pp` | `-1.0 pp` |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | No | 70.0% | 65.0% | 77.0% | **63.0%** | `-2.0 pp` | `-7.0 pp` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | Yes | 17.0% | 3.0% | 3.0% | **14.0%** | `+11.0 pp` | `-3.0 pp` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | No | 90.0% | 96.0% | 95.0% | **96.0%** | `+0.0 pp` | `+6.0 pp` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | Yes | 22.0% | 38.0% | 30.0% | **13.0%** | `-25.0 pp` | `-9.0 pp` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | No | 44.0% | 48.0% | 24.0% | **18.0%** | `-30.0 pp` | `-26.0 pp` |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | No | 30.0% | 5.0% | 22.0% | **25.0%** | `+20.0 pp` | `-5.0 pp` |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | No | 60.0% | 78.0% | 77.0% | **46.0%** | `-32.0 pp` | `-14.0 pp` |

### 5.4 Per-Task RoboLab Pooled Sim (`N=48/task`) / Real→Sim (`N=16/task`) on Isaac Sim `6.0.1.0`

| RoboLab Task | D3-Reuse | D13.2-A | D13.2-D | **D13.3** | `D13.3 − A` (Sim) | `D13.3 − D3` (Sim) |
|---|---:|---:|---:|---:|---:|---:|
| `FoodPacking1BoxesTask` | 60.4% / 0.0% | 58.3% / 6.2% | 64.6% / 6.2% | **66.7% / 6.2%** | `+8.3 pp` | `+6.2 pp` |
| `FoodPacking1CansTask` | 47.9% / 0.0% | 68.8% / 0.0% | 50.0% / 0.0% | **50.0% / 0.0%** | `-18.8 pp` | `+2.1 pp` |
| `FruitsOnionTask` | 56.2% / 31.2% | 58.3% / 12.5% | 56.2% / 50.0% | **39.6% / 50.0%** | `-18.8 pp` | `-16.7 pp` |
| `FruitsOnionToPlateTask` | 43.8% / 0.0% | 54.2% / 12.5% | 37.5% / 0.0% | **41.7% / 0.0%** | `-12.5 pp` | `-2.1 pp` |
| `LargerObjectRaisinBoxInBinTask` | 4.2% / 0.0% | 8.3% / 0.0% | 2.1% / 0.0% | **4.2% / 0.0%** | `-4.2 pp` | `+0.0 pp` |
| `MustardInLeftBinTask` | 56.2% / 18.8% | 52.1% / 18.8% | 43.8% / 18.8% | **45.8% / 18.8%** | `-6.2 pp` | `-10.4 pp` |
| `MustardInRightBinTask` | 43.8% / 0.0% | 56.2% / 0.0% | 37.5% / 0.0% | **41.7% / 0.0%** | `-14.6 pp` | `-2.1 pp` |
| `RubiksCubeTask` | 50.0% / 50.0% | 56.2% / 18.8% | 58.3% / 31.2% | **50.0% / 25.0%** | `-6.2 pp` | `+0.0 pp` |
| `SauceBottlesCrateTask` | 64.6% / 12.5% | 54.2% / 12.5% | 41.7% / 6.2% | **50.0% / 0.0%** | `-4.2 pp` | `-14.6 pp` |
| `SmallerObjectButterInBinTask` | 0.0% / 0.0% | 8.3% / 0.0% | 14.6% / 0.0% | **22.9% / 0.0%** | `+14.6 pp` | `+22.9 pp` |

---

## 6. Direct Answers to the Four Research Questions

### Q1. 恢复完整同域供体池及分域批统计后，Chain 能否恢复至 50%–53%？
- **实测结果**：`D13.3` 在 LIBERO Goal Chain (`N=1,000`) 上达到 **`46.40%`**（Default `47.60%` / Shifted `45.20%`），相对 `D13.2-A` (`44.50%`) 变化 **`+1.90 pp`**（95% CI `[-1.5, 5.3]`, McNemar `p=0.3043`），相对单域 `D3-CellReuse` (`52.70%`) 差值 **`-6.30 pp`**（95% CI `[-9.7, -2.9]`, `p=0.0004`）。
- **目标达成判断**：未恢复至 50%–53% 区间。

### Q2. 是否保留 Combo 约 44%、RoboLab Sim 约 47% 的表现？
- **LIBERO Combination (`N=1,000`)**：`D13.3` 达到 **`38.10%`**（Default `38.20%` / Shifted `38.00%`），相对 `D13.2-A` (`44.00%`) `-5.90 pp`（`p=0.0003`），相对 `D3-CellReuse` (`44.60%`) `-6.50 pp`（`p=0.0003`）。
- **RoboLab Sim (`N=480`, Isaac Sim 6.0.1)**：`D13.3` 达到 **`41.25%`**（Default `64.17%` / Shifted `18.33%`），相对 `D13.2-A` (`47.50%`) `-6.25 pp`（`p=0.0059`），相对 `D3-CellReuse` (`42.71%`) `-1.46 pp`（`p=0.5203`）；补充 RoboLab Real→Sim (`N=160`) 为 **`10.00%`**。

### Q3. Chain 改善来自第一阶段还是第二阶段转换？
- 相对 `D13.2-A`：Step-1 Ever 变化 **`-1.20 pp`**（`74.9%` vs `76.1%`, `p=0.4740`）；在配对 `both_step1` (`N=637`) 上，条件 Step-2 完成率变化 **`+4.40 pp`**（`64.2%` vs `59.8%`, 95% CI `[0.16, 8.63]`, McNemar `p=0.0486`）；`step1_only_timeout` 由 `284` 变为 `245`，`grasped_no_subgoal` 由 `231` 变为 `245`。

### Q4. 单一多源 Encoder 是否在跨环境宏平均上超过单域 D3？
- **3-Sim 跨环境宏平均 `(Combo + Chain + RoboLab Sim) / 3`**：`D13.3 = 41.92%` vs `D3-CellReuse = 46.67%`（`Δ = -4.75 pp`, Bootstrap 95% CI `[-6.8, -2.63]`, `p=0.0000`），相对 `D13.2-A` (`45.33%`) `Δ = -3.42 pp`（95% CI `[-5.5, -1.3]`, `p=0.0014`）。
- **2-Env 均衡宏平均 `0.5 * Mean(LIBERO Combo, Chain) + 0.5 * RoboLab Sim`**：`D13.3 = 41.75%` vs `D3-CellReuse = 45.68%`（`Δ = -3.93 pp`）；含 Real→Sim 的 4-Bench 宏平均：`D13.3 = 33.94%` vs `D3-CellReuse = 37.82%`。

---

## 7. Methodological Disclosure & Limitations

1. **Multi-Factor Bundling (No Over-Causal Attribution)**: Relative to `D13.2-A`, `D13.3` simultaneously modifies three coupled variables while holding total clip exposure strictly constant (`8.192M` clips): (a) **In-domain CellReuse candidate pool size** (`M = 127 -> 255` clips = `1,016 -> 2,040` active cells per domain), (b) **Per-domain batch statistics isolation** across `L_lam` (InfoNCE negatives, `ds_rms`, `dz_rms`, VICReg), `L_reg` (VICReg), and `detrend_2d_spatial_position`, and (c) **Optimizer update count & effective batch size** (`28,000` updates @ `B=256` -> `14,000` updates @ effective `B=512`, mapped via `virtual_step = 4000 + 2 * stage2_step` with exposure-matched compound EMA decay). Because all three factors change together in this single-variant study, observed differences between `D13.3` and `D13.2-A` reflect the **combined effect** of the split-domain full-pool protocol rather than isolated causal effects of any single factor.
2. **Single-Seed Caveat**: All pretraining and downstream policies use `seed=42` per protocol; reported Bootstrap CIs and McNemar/permutation tests quantify episode/cluster evaluation uncertainty conditional on the trained weights.
3. **Artifact Isolation**: All Phase 0 diagnostics, D13.3 checkpoints, representation probes, closed-loop rollouts, CSV tables (`outputs/tables/table1..table8.csv`), JSON summary (`outputs/d13_3_summary.json`), and figures (`outputs/figures/fig1..fig4.png`) are isolated under `exp_d/d13_3/` without modifying any historical experiment.


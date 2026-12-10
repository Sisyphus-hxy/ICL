# E43 Live Experiment Log — Symmetric Cross-Demo Exchange & Conditional Prefix Erasure

- **Start Date**: 2026-12-09
- **Workspace**: `/data2/huangxiangyun/project/icl/exp/e43`
- **Hardware**:
  - Phase 0 & Phase 1 Part 1: Physical GPU 4 (`RTX 6000D`, 85.6 GB).
  - Phase 1 Part 2 & Phase 2 (early): Physical GPU 6 (`RTX PRO 6000 Blackwell`, 97.9 GB) + Physical GPU 3 (`RTX 6000D`, 85.6 GB).
  - **2026-12-10 01:07 onward (Current)**: All active jobs vacated from GPU 3/6 and migrated strictly to **Physical GPU 0** (`RTX A6000`, 49.1 GB, `CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43`, `MUJOCO_EGL_DEVICE_ID=0`) + **Physical GPU 1** (`RTX A6000`, 49.1 GB, `CUDA_VISIBLE_DEVICES=GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272`, `MUJOCO_EGL_DEVICE_ID=1`). Low-RAM MuJoCo concurrency (`--workers 8`, max 1 eval + 1–2 lightweight jobs per A6000 to stay safely under 47.4 GiB VRAM and keep >140 GiB host RAM free).
- **Strict Protocol**: 100% unlabeled videos during pretraining; unmodified `156.1M X_Res_Vis`, strict 5% `S5` (`369` Combination / `700` Chain), `stride=16`, official MuJoCo harnesses (`seed_base=2000/1000`).

---

## Timeline & Progress

### Phase 0: Offline External Leakage Audit & Post-Hoc LEACE Baseline (COMPLETED)
Completed full external leakage audit on GPU 4 (`outputs/audit/phase0_leakage_audit.json`, `n_perm=500`, strictly conditioned on target `B` over `val` multi-`A` targets, `N=615`):

| Model | Pick->A @1 | Trans->B @1 (@5) | Trans A_leak | Place->B @1 | eRank | V-Info Trans (bits, p) | V-Info Place (bits, p) | CIRCE T / P (nHSIC) | CKA (within / sameB / ratio) | Drift (bnd / realT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E34-D` | 96.6% | 2.4% (13.4%) | 79.0% | 43.8% | 100.4 | 2.102 (0.002) | 1.550 (0.002) | 0.3605 / 0.2358 | 0.193 / 0.279 / 1.44 | 1.207 / 0.958 |
| `Rel-Reuse-v2` | 97.4% | 3.4% (11.4%) | 70.2% | 42.8% | 61.6 | 2.134 (0.002) | 1.577 (0.002) | 0.3721 / 0.2132 | 0.172 / 0.338 / 1.97 | 1.105 / 0.946 |
| `WholeVid-NoReuse-v2 (W=6)` | 97.0% | 3.6% (12.8%) | 71.4% | 46.0% | 81.8 | 2.144 (0.002) | 1.632 (0.002) | 0.3829 / 0.2164 | 0.169 / 0.309 / 1.83 | 1.065 / 0.955 |
| `WholeVid-RelReuse v1 (W=4)` | 97.8% | 6.6% (28.0%) | 69.4% | 45.4% | 144.1 | 2.140 (0.002) | 1.609 (0.002) | 0.4172 / 0.2521 | 0.212 / 0.299 / 1.41 | 1.105 / 0.954 |
| `WholeVid-RelReuse v3 (W=6,H=5)` | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.9 | 2.155 (0.002) | 1.638 (0.002) | 0.4307 / 0.2228 | 0.187 / 0.380 / 2.03 | 1.001 / 0.918 |
| `NoReuse-v2 + LEACE` | 96.2% | 4.0% (14.6%) | 71.4% | 44.4% | 75.8 | 1.908 (0.002) | 1.501 (0.002) | 0.2537 / 0.1964 | 0.148 / 0.358 / 2.41 | 1.097 / 0.946 |
| `RelReuse-v3 + LEACE` | 97.4% | **11.4% (38.2%)** | **53.0%** | 48.0% | 73.6 | **1.898** (0.002) | 1.524 (0.002) | **0.2536 / 0.1762** | **0.148 / 0.434 / 2.92** | 1.050 / **0.904** |

**Key Phase 0 Insight**:
1. All 5 E42 models retain `2.10–2.16 bits` of conditional V-Information `I_V(z_op_trans -> A | B)` (`p=0.002`); `WholeVid-RelReuse v3` improves cosine NN retrieval (`Trans->B@1 = 9.8%`, `A_leak = 59.8%`) without reducing linear source-prefix information (`2.155 bits`, `CIRCE = 0.4307`).
2. Stratified oblique LEACE (rank-10 erasure on `(trans, place)` within `B`, `erasure_ratio = 0.0` on train) preserves `Pick->A @1 = 97.4%` and `eRank = 73.6`, cuts `CIRCE` by `-41%` (`0.4307 -> 0.2536`), boosts `CKA ratio` `2.03 -> 2.92`, and pushes `Trans->B@1` to `11.4%` (`A_leak = 53.0%`), yet still leaves `1.90 bits` of phase-specific/nonlinear prefix leakage — motivating Phase 1 `WholeVid-SymQuotient`.

### Phase 1 Pretraining & External Leakage Audit (100% COMPLETED — All 9 Encoders)
Completed 16K-step (`W=6, H=5`) pretraining + external leakage audit (`outputs/audit/phase1_*.json`) for all 9 controlled encoders:

| Model (`W=6, H=5`, 16K, 100% Unlabeled) | Pick->A @1 | Trans->B @1 (@5) | Trans A_leak | Place->B @1 | eRank | V-Info T / P (bits) | CIRCE T / P (nHSIC) | CKA (in / sB / ratio) | Drift (bnd / realT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E42 WholeVid-RelReuse v3` (ref) | 97.2% | 9.8% (33.0%) | 59.8% | 48.4% | 75.9 | 2.155 / 1.638 | 0.4307 / 0.2228 | 0.187 / 0.380 / 2.03 | 1.001 / 0.918 |
| `E43-Ctrl-SingleVidCI (lp=0.25)` | 95.8% | 5.0% (13.8%) | 67.4% | 46.4% | 97.0 | 2.053 / 1.527 | 0.2699 / 0.1533 | 0.131 / 0.312 / 2.39 | 1.118 / 0.952 |
| `E43-SymQ-Frozen (v1, lp=0.10)` | 97.2% | 8.2% (29.4%) | 59.8% | 51.2% | 70.4 | 2.114 / 1.563 | 0.3980 / 0.1861 | 0.166 / 0.381 / 2.30 | 0.968 / 0.919 |
| `E43-SymQ-Frozen (v1, lp=0.25)` | 96.2% | 8.8% (35.2%) | 55.8% | **51.6%** | 63.4 | 2.122 / 1.605 | 0.3828 / 0.1608 | 0.153 / 0.411 / 2.68 | 0.907 / 0.909 |
| `E43-SymQ-TopLoRA (v1, lp=0.10)` | 96.2% | 8.4% (33.2%) | 57.2% | 49.6% | 61.9 | 2.097 / **1.504** | 0.4005 / 0.1858 | 0.158 / 0.375 / 2.38 | 0.867 / 0.914 |
| `E43-SymQ-TopLoRA (v1, lp=0.25)` | 96.4% | **13.0% (39.0%)** | **53.2%** | 49.6% | 53.8 | **2.080** / 1.554 | 0.3756 / **0.1561** | **0.145 / 0.400 / 2.76** | **0.778 / 0.908** |
| `E43-SymQ-v2-Frozen (lp=0.05)` | **97.6%** | 6.8% (25.6%) | 66.0% | 49.6% | **76.5** | 2.164 / 1.670 | 0.4130 / 0.2179 | 0.183 / 0.378 / 2.06 | 1.033 / 0.929 |
| `E43-SymQ-v2-Frozen (lp=0.10)` | 97.2% | 7.8% (27.6%) | 64.4% | 50.0% | **76.5** | 2.143 / 1.639 | 0.4144 / 0.2158 | 0.183 / 0.379 / 2.07 | 1.032 / 0.929 |
| `E43-SymQ-v2-Frozen (lp=1.00)` | 96.8% | 5.4% (19.6%) | 69.2% | 46.2% | 66.7 | 2.153 / 1.584 | 0.3794 / 0.2007 | 0.172 / 0.368 / 2.14 | 1.073 / 0.935 |
| `E43-SymQ-v2-TopLoRA (lp=0.10)` | 97.4% | 8.2% (28.2%) | 63.6% | 50.2% | 75.4 | 2.132 / 1.588 | 0.4200 / 0.2252 | 0.180 / 0.380 / 2.11 | 0.945 / 0.928 |
| `E43-SymQ-v3-Asym (lp=0.25)` | 97.4% | 6.2% (21.6%) | 67.4% | 47.2% | 70.1 | 2.177 / 1.589 | 0.4001 / 0.2115 | 0.172 / 0.371 / 2.16 | 1.057 / 0.928 |

**Key Phase 1 Observations**:
1. **`SymQ v1`** reduced offline leakage (`TopLoRA lp=0.25`: `Trans->B@1=13.0%`, `A_leak=53.2%`, `CKA ratio=2.76`, `Boundary Drift=0.778`), while compressing `eRank` (`75.9 -> 63.4/61.9/53.8`).
2. **`E43-Ctrl-SingleVidCI`** reduced within-episode correlation (`CIRCE = 0.2699 / 0.1533`, `V-Info = 2.053 / 1.527`, `CKA_within = 0.131`) while expanding `eRank` to `97.0`, despite low cross-task cosine retrieval (`Trans->B@1 = 5.0%`). Downstream closed-loop evaluation (below) showed `50.10%` on Combination, exceeding all other E42/E43 arms.
3. **`E43-SymQ-v2`** restored `eRank = 75.4–76.5` and lowered stitched dynamics loss (`stf = 0.1616` on `TopLoRA` / `0.1673` on `Frozen`), with `v2-Frozen lp=0.05` reaching `Val MSE10 = 0.02578`.
4. **`E43-SymQ-v3-Asym (lp=0.25)`** (asymmetric one-way `u_{i<-j}` on dynamics/InfoNCE + `w_sym`-gated `L_prefix`) reached `eRank = 70.1`, `Trans->B@1 = 6.2%` (`< 10%`), `A_leak = 67.4%`. Per Part 0 gating criteria (`Trans->B@1 >= 10%`), downstream policy training was skipped.

### Phase 2 Closed-Loop `S5` Results Log (Finalized 2026-12-10 07:02)

#### A. LIBERO Spatial Combination Unseen-10 (Strict 5% `S5 = 369`, `N=1,000` aligned `Def+Shf`, seed 42)
| Model (`W=6, H=5` unless noted) | Val MSE10 | Default (500) | Shifted (500) | **Def+Shf Mean** | CF (200) | No-Demo (200) | `wp / ng` (/1000) | `mean_max_w` | Paired McNemar vs E42 `v3` (`44.6%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E34-D` (ref) | — | 40.20% | 40.80% | 40.50% | 1.50% | 0.00% | 533 / 57 | 0.210 | `-4.10 pp` (`p=0.033`) |
| `E42 Rel-Reuse-v2 (16f)` (ref) | 0.02588 | 43.60% | 45.60% | 44.60% | 1.50% | 0.00% | 497 / 56 | 0.483 | `0.00 pp` |
| `E42 WholeVid-NoReuse-v2 (W6)` (ref) | 0.02558 | 38.60% | 41.00% | 39.80% | — | — | 529 / 70 | 0.480 | `-4.80 pp` (`p=0.0073`) |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.02584 | 45.80% | 43.40% | 44.60% | 0.50% | 0.00% | 504 / 45 | 0.447 | reference |
| `E43 NoReuse-v2 + LEACE` | 0.02508 | 40.80% | 39.20% | 40.00% | 0.50% | 0.00% | 527 / 68 | 0.413 | `-4.60 pp` (`p=0.0047`); vs `NoReuse-v2`: `+0.20 pp` (`p=0.95`) |
| `E43 RelReuse-v3 + LEACE` | 0.02604 | 45.60% | 44.40% | 45.00% | 1.00% | 0.00% | 493 / 48 | 0.381 | `+0.40 pp` (`p=0.85`); vs `NoReuse-v2`: `+5.20 pp` (`p=0.0029`) |
| **`E43-Ctrl-SingleVidCI`** | 0.02604 | **51.20%** | **49.00%** | **50.10%** | 0.00% | 0.00% | **430** / 64 | 0.418 | **`+5.50 pp` (`p=0.0013`)**; vs `NoReuse-v2`: **`+10.30 pp` (`p=4.7e-9`)** |
| `E43-SymQ-Frozen (v1, lp=0.10)` | 0.02613 | 41.60% | 38.40% | 40.00% | 0.00% | 0.00% | 538 / 55 | 0.402 | `-4.60 pp` (`p=0.0033`) |
| `E43-SymQ-Frozen (v1, lp=0.25)` | 0.02585 | 37.00% | 35.20% | 36.10% | 0.50% | 0.00% | 597 / 36 | 0.373 | `-8.50 pp` (`p=3.0e-7`) |
| `E43-SymQ-TopLoRA (v1, lp=0.10)` | 0.02591 | 36.80% | 40.80% | 38.80% | 0.00% | 0.00% | 553 / 54 | 0.391 | `-5.80 pp` (`p=2.3e-4`) |
| `E43-SymQ-v2-Frozen (lp=0.05)` | 0.02578 | 42.20% | 40.80% | 41.50% | 1.00% | 0.00% | 528 / 48 | 0.451 | `-3.10 pp` (`p=0.052`); vs `NoReuse-v2`: `+1.70 pp` (`p=0.32`) |
| `E43-SymQ-v2-Frozen (lp=0.10)` | 0.02605 | 37.80% | 34.20% | 36.00% | 0.50% | 0.00% | 575 / 58 | 0.442 | `-8.60 pp` (`p=1.9e-8`) |

#### B. LIBERO Goal Chain Long-Horizon (Strict 5% `S5 = 700`, `N=1,000` aligned `Def+Shf`, seed 42)
| Model | Val MSE10 | Default (500) | Shifted (500) | **Def+Shf Mean** | CF (500) | No-Demo (200) | `Step1 Ever` | `s1_timeout` (/1000) | Paired McNemar vs E42 `v3 (W6)` (`62.6%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `E42 WholeVid-NoReuse (W4)` (ref) | 0.01040 | 61.40% | 63.20% | 62.30% | 64.20% | 0.00% | 86.2% | 214 | `-0.30 pp` |
| `E42 WholeVid-RelReuse v1 (W4H3)` (ref) | 0.01026 | 69.40% | 71.20% | 70.30% | 66.00% | 0.00% | 90.4% | 182 | `+7.70 pp` (`p=3.7e-6`) |
| `E42 WholeVid-RelReuse v3 (W6H5)` (ref) | 0.01033 | 63.20% | 62.00% | 62.60% | 64.20% | 0.00% | 87.2% | 221 | reference |
| `E43-SymQ-Frozen (v1, lp=0.25)` (`W6H5`) | 0.01007 | 63.40% | 63.60% | 63.50% | 64.80% | 0.50% | 85.5% | 196 | `+0.90 pp` (`p=0.60`) |
| `E43 RelReuse-v3 + LEACE` (`W6H5`) | 0.01054 | 67.80% | 66.20% | **67.00%** | 64.40% | 0.00% | 89.3% | 198 | **`+4.40 pp` (`p=0.0047`)**; vs `v1 (W4)`: `-3.30 pp` (`p=0.039`) |

---

### Part 0 Minimal Wrap-Up Status (2026-12-10 07:02 — COMPLETED)
- Canceled queued 3-seed replications (`seed=101, 202`) and additional `lambda_prefix` sweeps.
- Completed `E43-Ctrl-SingleVidCI` Combination closed-loop (`50.10%`, `+5.50 pp` vs E42 `v3`, `p=0.0013`).
- Completed `E43-SymQ-v3-Asym (lp=0.25)` offline audit (`eRank=70.1`, `Trans->B@1=6.2% < 10%`; downstream policy training skipped per Part 0 gate).
- Completed `E43 RelReuse-v3 + LEACE` Goal Chain `S5` policy (`best_val_mse10=0.01054 @21448`, `grip=98.02%`) and 4-protocol closed-loop evaluation (`67.00%`, `+4.40 pp` vs E42 `v3 W=6`, `p=0.0047`).
- Generated final `outputs/e43_summary.json`, figures in `outputs/figures/`, and final reports `E43_REPORT.md` / `REPORT.md`.

# D13 — Universal Behavior Encoder: LIBERO + DROID 30K Final Report

> **Seed**: `seed=42` (exploratory single-seed evidence; per D12, downstream policy training coherent seed SD is `±5.2–7.3 pp` on Combination and `±2.3–6.0 pp` on Goal Chain).
> **Protocol**: Frozen DINOv2 Reg-B/14 4×4 patches (`W=0`, `0.80s` / `4` frames @ `5.0 Hz` / `1.25 Hz` chunks on BOTH LIBERO 20 FPS & DROID 15 FPS), unmodified `42.57M` `D2SpatialBehaviorEncoder`, shared multi-source Stage-1 & multi-source frozen Anchor `E0`, domain-alternating full `B=256` batches, exposure-matched scaled compute budget, unmodified frozen `32×768` export & `37.54M` `D2CompactPolicy` (`5% S5`, `H_pred=16`, `H_exec=12`, `N=1,000 + CF + NoDemo`).

---

## 1. Historical Multi-Source Negative-Transfer Audit & Data/Budget Audit

| Root Cause Factor | Historical Evidence (`E34–E41`, `D2–D12`) | D13 Fix |
|---|---|---|
| 1. Insufficient Training Budget & LIBERO Exposure Dilution | E37/E38 scaled data 6x (10K -> 60K) while keeping steps fixed at 24K, starving LIBERO to 36 clips/batch (0.864M total exposures vs 4.99M in E41 and 4.10M in D3). | Compute exact exposure-matched budget scaling: total_steps = ceil(16000 * max(1/p_libero, N_droid/(N_libero*p_droid))), synchronously scaling Stage 1, Stage 2, warmup/decay, Anchor calibration, and preserving step 16,000 checkpoint to separate data vs compute. |
| 2. Severe Sampling Imbalance & Cross-Domain Donor Pool Crowding | E37/E38 put 82.8% DROID (212/256) in every batch, shrinking LIBERO's in-domain Reuse candidate pool to 35 clips and letting DROID dominate batch-level gradients & Metric loss. | Balanced multi-source sampling with domain-alternating full B=256 batches (LIBERO batch = exact 176 Chain + 80 Combo; DROID batch = 256 distinct physical trajectories). Full B=256 (2,048 active cells) in-domain Reuse candidate pool per domain; zero forced sim<->real routing. |
| 3. Temporal Scale Mismatch (15 FPS vs 20 FPS) | E37/E38/E40 used 16 raw frames identically on 20 FPS LIBERO (0.80s) and 15 FPS DROID (1.067s, 33.3% longer horizon), forcing shared Encoder dynamics across mismatched time scales. | Enforce strict 0.80s window (4 sampled frames @ 5.0 Hz, dt=0.20s, 1.25 Hz chunks) on BOTH domains: LIBERO 20 FPS stride=4, DROID 15 FPS stride=3 (or frame_step=3 if stride=1), hard-asserted in DroidP4x4Index. |
| 4. Anchor E0 Domain Shift & Dynamic Target Scale Mismatch | A LIBERO-only Anchor E0 is OOD on real-world DROID pixels; and a single pooled target_y_rms can let the higher-variance domain dominate Reuse MSE & Anchor gradients. | Train shared multi-source Stage-1 LAM from step 0 mixing LIBERO+DROID, freeze multi-source Anchor E0 at stage1_steps, and calibrate target_y_rms per domain (monitoring both raw and normalized scales plus per-domain encoder gradient ratios). |
| 5. Same-Trajectory Multi-View Leakage in DROID | DROID has 2 exterior camera pairs (L,W) & (R,W) per physical trajectory sharing the same wrist camera; naive view-level ep IDs allow trivial self-matching shortcuts. | Assign canonical ep_id = DROID_EP_ID_BASE + physical_ep_id shared across both camera pairs, draw 256 distinct physical trajectories per DROID batch, mask ep_query != ep_donor in Router, and explicitly audit zero-shared-wrist (L,0 vs R,0) consistency on held-out DROID. |

## 2. Multi-Source Pretraining Budget, Exposure & Convergence

*Pretraining has not been executed yet.*

## 3. LIBERO Closed-Loop Official Evaluation (5-Model Comparison, `seed=42`, `N=1,000`)

### 3.1 LIBERO Combination Unseen-10 (`seed_base=2000`)

| Model | Default | Shifted | **Pooled SR** | BiB (300) | Non-BiB (700) | CleanGrasp | Post-Grasp cSR | `wb / wp / ng` | CF / NoDemo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 35.40% | 37.20% | **36.30%** | 14.00% | 45.86% | 89.00% | 40.79% | 11 / 527 / 99 | 0.0% / 0.0% |
| **LAM_Base (LIBERO-only)** | 36.60% | 39.60% | **38.10%** | 21.00% | 45.43% | 88.20% | 43.20% | 17 / 501 / 101 | 1.5% / 0.0% |
| **D3-CellReuse (LIBERO-only)** | 48.20% | 41.00% | **44.60%** | 13.33% | 58.00% | 93.10% | 47.91% | 14 / 485 / 55 | 1.0% / 0.0% |

### 3.2 LIBERO Goal Chain (`seed_base=1000`)

| Model | Default | Shifted | **Pooled SR** | Step1 Ever | `Step2|Step1` | CF DFR (Orig) | NoDemo | `s1_to / g_no_sg / s1_reg / ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 40.60% | 40.60% | **40.60%** | 68.40% | 59.36% | 36.8% (0.0%) | 0.0% | 255 / 302 / 23 / 14 |
| **LAM_Base (LIBERO-only)** | 51.00% | 49.40% | **50.20%** | 79.00% | 63.54% | 50.8% (0.0%) | 0.0% | 253 / 199 / 35 / 11 |
| **D3-CellReuse (LIBERO-only)** | 53.40% | 52.00% | **52.70%** | 76.70% | 68.71% | 53.8% (0.0%) | 0.0% | 206 / 227 / 30 / 6 |

### 3.3 Core Scaling & Interaction Contrasts (`Scaling_LAM`, `Scaling_Reuse`, `Interaction`)

| Benchmark | `Scaling_LAM` (`D13-LAM − LAM_Base`) | `Scaling_Reuse` (`D13-Reuse − D3`) | **`Interaction` (`Scaling_Reuse − Scaling_LAM`)** |
|---|---|---|---|
| **combination** | *pending D13 runs* | *pending D13 runs* | *pending D13 runs* |
| **chain** | *pending D13 runs* | *pending D13 runs* | *pending D13 runs* |

## 4. Direct Answers to the Five Core Research Questions

1. **Does co-training with DROID 30K improve or harm LIBERO closed-loop control?**
   - *Populated automatically once `D13-LAM` and `D13-Reuse` closed-loop runs complete (compare `Scaling_LAM`, `Scaling_Reuse`, and 16K vs full-budget milestones).* 
2. **Does CellReuse utilize additional unlabeled video more effectively than LAM?**
   - *Evaluated directly via paired episode-level `Interaction = Scaling_Reuse - Scaling_LAM` and held-out Reuse gains on LIBERO & DROID.*
3. **Are D3's foreground gating and dual-stream non-redundancy preserved under multi-source training?**
   - *Evaluated via `exported_z_op_bot24_over_top8`, Active-Cell cam0/cam1 distribution, `z_ctx ↔ z_op` CKA/Ridge $R^2$, and Phase 0E-KV joint-zeroing redundancy ratio.*
4. **Did the scaled compute budget achieve sufficient convergence?**
   - *Evaluated via tail validation trend (`convergence`), `16K` vs final milestone deltas, and per-domain equivalent epochs.*
5. **Is further scaling of unlabeled video data and Encoder capacity warranted?**
   - *Synthesized from Interaction magnitude, DROID vs LIBERO representation utilization, and single-seed variance caveats.*


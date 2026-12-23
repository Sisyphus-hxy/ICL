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

| Run | Total Steps | Scale | LIBERO Clips (Equiv Epochs) | DROID Clips (Equiv Epochs) | Peak VRAM | Converged |
|---|---:|---:|---:|---:|---:|:---:|
| `stage1` | 19819 | 4.9545x | 2536960 (9.549 ep) | 2536704 (3.854 ep) | 74.92 GiB | False |
| `d13_lam` | 79273 | 4.9545x | 10147072 (38.194 ep) | 10146816 (15.417 ep) | 74.94 GiB | False |
| `d13_reuse` | 79273 | 4.9545x | 10147072 (38.194 ep) | 10146816 (15.417 ep) | 77.43 GiB | True |

## 3. LIBERO Closed-Loop Official Evaluation (5-Model Comparison, `seed=42`, `N=1,000`)

### 3.1 LIBERO Combination Unseen-10 (`seed_base=2000`)

| Model | Default | Shifted | **Pooled SR** | BiB (300) | Non-BiB (700) | CleanGrasp | Post-Grasp cSR | `wb / wp / ng` | CF / NoDemo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 35.40% | 37.20% | **36.30%** | 14.00% | 45.86% | 89.00% | 40.79% | 11 / 527 / 99 | 0.0% / 0.0% |
| **LAM_Base (LIBERO-only)** | 36.60% | 39.60% | **38.10%** | 21.00% | 45.43% | 88.20% | 43.20% | 17 / 501 / 101 | 1.5% / 0.0% |
| **D3-CellReuse (LIBERO-only)** | 48.20% | 41.00% | **44.60%** | 13.33% | 58.00% | 93.10% | 47.91% | 14 / 485 / 55 | 1.0% / 0.0% |
| **D13-LAM (LIBERO+DROID30K)** | 33.80% | 32.60% | **33.20%** | 5.00% | 45.29% | 93.30% | 35.58% | 16 / 601 / 51 | 0.5% / 0.0% |
| **D13-Reuse (LIBERO+DROID30K)** | 41.20% | 38.60% | **39.90%** | 12.67% | 51.57% | 94.70% | 42.13% | 12 / 548 / 41 | 0.5% / 0.0% |

### 3.2 LIBERO Goal Chain (`seed_base=1000`)

| Model | Default | Shifted | **Pooled SR** | Step1 Ever | `Step2|Step1` | CF DFR (Orig) | NoDemo | `s1_to / g_no_sg / s1_reg / ng` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure DINO 1.25Hz** | 40.60% | 40.60% | **40.60%** | 68.40% | 59.36% | 36.8% (0.0%) | 0.0% | 255 / 302 / 23 / 14 |
| **LAM_Base (LIBERO-only)** | 51.00% | 49.40% | **50.20%** | 79.00% | 63.54% | 50.8% (0.0%) | 0.0% | 253 / 199 / 35 / 11 |
| **D3-CellReuse (LIBERO-only)** | 53.40% | 52.00% | **52.70%** | 76.70% | 68.71% | 53.8% (0.0%) | 0.0% | 206 / 227 / 30 / 6 |
| **D13-LAM (LIBERO+DROID30K)** | 42.40% | 44.60% | **43.50%** | 74.10% | 58.70% | 43.4% (0.0%) | 0.0% | 289 / 249 / 17 / 10 |
| **D13-Reuse (LIBERO+DROID30K)** | 48.00% | 45.00% | **46.50%** | 75.90% | 61.26% | 45.4% (0.0%) | 0.0% | 258 / 223 / 36 / 18 |

### 3.3 Core Scaling & Interaction Contrasts (`Scaling_LAM`, `Scaling_Reuse`, `Interaction`)

| Benchmark | `Scaling_LAM` (`D13-LAM − LAM_Base`) | `Scaling_Reuse` (`D13-Reuse − D3`) | **`Interaction` (`Scaling_Reuse − Scaling_LAM`)** |
|---|---|---|---|
| **combination** | `-4.90 pp` (`[-8.1, -1.8]`, p=`0.003118`) | `-4.70 pp` (`[-8.1, -1.4]`, p=`0.006904`) | **`+0.20 pp`** (`[-4.4, 4.9]`, perm p=`0.966203`) |
| **chain** | `-6.70 pp` (`[-10.3, -3.1]`, p=`0.000396`) | `-6.20 pp` (`[-9.8, -2.5]`, p=`0.001156`) | **`+0.50 pp`** (`[-4.5, 5.5]`, perm p=`0.874613`) |

### 3.4 Compute Budget Separation (`16K` Shared Stage-1 Control vs `79.3K` Scaled Budget)

| Benchmark | `D13-LAM @ 16K` (Shared Stage-1) | `D13-LAM @ 79.3K` (5× Scaled) | Budget Gain (`79.3K − 16K`) | Residual Multi-Source Gap (`79.3K − LAM_Base`) |
|---|---:|---:|---:|---:|
| **LIBERO Combination** (`N=1,000`) | `27.60%` (`def 28.8% / shf 26.4%`) | **`33.20%`** (`def 33.8% / shf 32.6%`) | **`+5.60 pp`** | `-4.90 pp` |
| **LIBERO Goal Chain** (`N=1,000`) | `39.80%` (`def 40.4% / shf 39.2%`, CF `41.0%`) | **`43.50%`** (`def 42.4% / shf 44.6%`, CF `43.4%`) | **`+3.70 pp`** | `-6.70 pp` |

### 3.5 Frozen Representation & Dual-Stream Diagnostics (LIBERO + DROID + Phase 0E-KV)

| Model | LIBERO `z_op eRank` | DROID `z_op eRank` | LIBERO `c4 CKA(ctx,op)` | `bot24/top8` (LIBERO / DROID) | `cam0 / cam1` Top-8 (LIBERO) | `Active P@8` (LIBERO / DROID) | Phase 0E-KV `red_kv` (Combo / Chain) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LAM_Base** | `124.5` | `148.4` | `0.788` | `1.012 / 0.992` | `59.3% / 40.8%` | `0.139 / 0.521` | `3.11 / 5.55` |
| **D3-CellReuse** | `110.0` | `28.5` | `0.222` | `0.039 / 0.044` | `24.8% / 75.2%` | `0.450 / 0.561` | `0.96 / 1.40` |
| **D13-LAM** | `59.8` | `49.2` | `0.908` | `0.816 / 0.885` | `68.6% / 31.4%` | `0.089 / 0.581` | `1.64 / 1.24` |
| **D13-Reuse** | `114.0` | `40.8` | `0.196` | **`0.036 / 0.037`** | `79.7% / 20.3%` | `0.066 / 0.566` | **`0.92 / 0.93`** |

---

## 4. Direct Answers to the Five Core Research Questions

1. **混入 DROID 30K 是否改善或损害 LIBERO 闭环表现？**
   - **明确损害（固定 42.57M 容量下存在统计显著的负迁移）**：在曝光量严格对齐的 79.3K 预算下，两类模型在两个 LIBERO 基准上均显著下降：
     - **Combination (`N=1,000`)**：`Scaling_LAM = -4.90 pp`（`p=0.0031`，`38.10% → 33.20%`），`Scaling_Reuse = -4.70 pp`（`p=0.0069`，`44.60% → 39.90%`）。
     - **Goal Chain (`N=1,000`)**：`Scaling_LAM = -6.70 pp`（`p=0.0004`，`50.20% → 43.50%`），`Scaling_Reuse = -6.20 pp`（`p=0.0012`，`52.70% → 46.50%`）；配对 `both_step1` 上 `D13-LAM vs LAM_Base = -8.44 pp (p=0.00024)`，`D13-Reuse vs D3 = -3.25 pp (p=0.159)`。
   - **数据 vs 算力拆分**：保留 `16K` 共享 Stage-1 对照证实，若沿用原 16K 预算会跌到 `27.60% / 39.80%`（-10.5 pp）；按 `4.95×` 扩算力分别追回了 `+5.60 pp`（Combination）与 `+3.70 pp`（Goal Chain），但仍剩余 `-4.7 ~ -6.7 pp` 的多源表征容量稀释。
2. **CellReuse 是否比 LAM 更有效地利用新增无标签视频？**
   - **在 LIBERO 闭环绝对性能上，`D13-Reuse` 仍全面领先 `D13-LAM`**（Combination **`39.90% vs 33.20%` (`+6.70 pp`)**；Goal Chain **`46.50% vs 43.50%` (`+3.00 pp`)**，且两基准均大幅高于 `Pure DINO` `36.30% / 40.60%`，而 `D13-LAM` 在 Combination 上跌破了 `Pure DINO`）。
   - **但就“增量数据缩放交互项（`Interaction = Scaling_Reuse − Scaling_LAM`）”而言，LIBERO 上接近零**：Combination `+0.20 pp (perm p=0.966)`、Goal Chain `+0.50 pp (perm p=0.875)`，两者承受了几乎同等幅度的多源容量稀释。
   - **跨本体 RoboLab-DROID 补充证据**（见 [robolab/REPORT_ROBOLAB.md](robolab/REPORT_ROBOLAB.md)）：在仿真 Prompt 上 `D13-Reuse` 因多源长训后 RoboLab 有效秩坍缩（`eRank 32.8 → 5.1`）下降 `-7.92 pp`，但在**真机 DROID 1.0.1 视频 Prompt（`real_demo`, N=160）**上，`D13-Reuse` 位列五模型第一（`18.75%`，相对 `D3` `+3.12 pp`、相对 `Pure DINO` `+5.00 pp` p=`0.096`，`Interaction = +3.75 pp`），展现出探索性的跨背景真机→仿真迁移优势。
3. **D3 的前景门控与双流表征特性在多源训练下是否保持？**
   - **背景抑制与双流非冗余完全保持，但 LIBERO 上的活跃格子视角分布发生了漂移**：
     - 背景抑制：`D13-Reuse` 在 LIBERO / DROID 上的 `exported_z_op_bot24_over_top8` 分别为 **`0.0362 / 0.0368`**（与 `D3` 的 `0.0389 / 0.0442` 一致，严格保持 `bg_floor=0.05`）。
     - 双流非冗余：`cell_center4_cka(z_ctx, z_op) = 0.196`（低于 `D3` `0.222`，远低于 `D13-LAM` `0.908`）；Phase 0E-KV 联合置零冗余比 `red_kv = 0.92`（Combo）/ `0.93`（Chain），与 `D3`（`0.96 / 1.40`）同等低冗余。
     - **关键异常**：DROID 真机腕部相机运动幅值极大，导致多源共享编码器在 DROID 上将 `94.2%` Top-8 活跃格子集中在腕部（`cam1`，`P@8=0.566`），而在 LIBERO 上反过来把 `79.7%` Top-8 漂移到了第三视角（`cam0`，`P@8` 从 `D3` 的 `0.450` 跌至 `0.066`），这是 LIBERO 受损的重要表征成因。
4. **扩大训练预算后是否充分收敛？**
   - **相对 16K 明显改善并趋于稳定，但不同分支收敛态有差异**：按 `4.9545×` 扩展至 `79,273` 步（LIBERO `38.2` 等效 epoch、DROID `15.4` 等效 epoch）后，`d13_reuse` 满足尾部收敛判据（`converged=True`），`d13_lam` 尾部仍有缓慢下降（`converged=False`）；16K → 79.3K 带来了 `+3.7 ~ +5.6 pp` 闭环提升，证明同步扩展预算必要且有效。
5. **是否值得继续扩大无标签训练集与 Encoder 模型规模？**
   - **在保持当前 42.57M 固定容量和无域归一化门控的前提下，不建议直接继续扩大无标签视频集**；单种子 `seed=42` 证据清楚指出两项前置瓶颈：
     1. **模型容量瓶颈**：42.57M 编码器同时承载 LIBERO 与 DROID 30K（`658K` chunks）在两域仿真闭环上均出现负迁移，需要**同步扩大 Encoder 容量**（而非仅扩数据）；
     2. **跨相机视角与秩坍缩控制**：需为不同相机流（静态外部相机 vs 运动腕部相机）做分视角显著性归一化以防 `cam0/cam1` 活跃格子漂移，并在长预算 Reuse 预训练中加入方差/协方差防秩坍缩正则（避免 DROID 仿真上的 `eRank 32.8 → 5.1`）。
   - *单种子声明*：本轮全程采用 `seed=42`（参考 D12 三物种协同方差：Combination ±5.2–7.3 pp、Goal Chain ±2.3–6.0 pp），上述结论作为强探索性证据，正式规模化前建议在修复上述两项机制后补齐多种子验证。

---

## 5. Companion Cross-Embodiment Benchmark (RoboLab-DROID)

- Complete 5-model × 5-protocol Isaac Sim 5.0 closed-loop evaluation (`4,960` rollouts, including real-world DROID 1.0.1 video prompting): [robolab/REPORT_ROBOLAB.md](robolab/REPORT_ROBOLAB.md) & [robolab/outputs/robolab_summary.json](robolab/outputs/robolab_summary.json).


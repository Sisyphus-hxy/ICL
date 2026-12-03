# E28-CL — Closed-Loop Experience-Augmented ICL Evaluation Report

**Date**: 2026-12-03  
**Evaluated Checkpoint**: Frozen E28 Stage 1B `E28-B` ([ema_final.pt](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/models/s1b_e28_b_e27_tokens/ema_final.pt)), wrapping 100% frozen `E24-B0` ([best.pt](file:///data2/huangxiangyun/project/icl/exp/e24/outputs/phase_a/policies/C_full_s5_k8/seed42/best.pt)), frozen G2 Full encoder, frozen E26 encoders, frozen S5 Action Proxy, and frozen E27 Reranker ([best.pt](file:///data2/huangxiangyun/project/icl/exp/e27/outputs/rerankers/e27_full/best.pt)) — **ZERO retraining, ZERO architecture modifications, ZERO U95 action labels**.  
**Total Real MuJoCo Rollouts Executed**: **9,786** (`300` Smoke Test + `7,986` Primary 6-Condition Full Paired Evaluation + `1,500` 2×2 Attribution Diagnostics), with **`0` `init_sha256` mismatches** across every paired trial.  
**Hardware**: Physical GPU 1 (`NVIDIA RTX A6000`, `GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272`, `bpp/env/bpp` cu118, EGL=1) & Physical GPU 5 (`NVIDIA RTX 6000D`, `GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5`, `bpp/env/bpp-sm120` cu128 server + EGL=5 workers).

---

## 1. Executive Summary & Core Verdict

### Core Success Criteria Audit (Primary 6-Condition Paired Benchmark, Pooled `n = 1,331`)

| Criterion | Target | Observed Result (Pooled `n = 1,331`) | Paired 95% CI & Exact McNemar `p` | Verdict |
|---|---|---|---|---|
| **Primary 1**: Incomplete Demo + Correct Memory vs Incomplete Demo | $SR(\text{C}) > SR(\text{B})$ | **16.75%** (`223/1,331`) vs **16.45%** (`219/1,331`) | **+0.30 pp** `[-1.73, +2.33]`, `99W/95L`, `p = 0.830` | **NOT MET (Null)** |
| **Primary 2a**: Correct Memory vs Random Memory | $SR(\text{C}) > SR(\text{D})$ | **16.75%** (`223/1,331`) vs **16.53%** (`220/1,331`) | **+0.23 pp** `[-1.73, +2.25]`, `91W/88L`, `p = 0.881` | **NOT MET (Null)** |
| **Primary 2b**: Correct Memory vs Wrong-Task Memory | $SR(\text{C}) > SR(\text{E})$ | **16.75%** (`223/1,331`) vs **16.68%** (`222/1,331`) | **+0.08 pp** `[-1.95, +2.03]`, `95W/94L`, `p = 1.000` | **NOT MET (Null)** |
| **Masking Validity**: Intact Demo vs Masked Step-2 Demo | $SR(\text{B}) \ll SR(\text{A})$ | **16.45%** vs **59.50%** (`792/1,331`) | **-43.05 pp** `[-46.06, -39.97]`, `p = 3.1e-125` | **VERIFIED (Surgical)** |
| **Exploratory (Condition F)**: No Demo + E27 Memory-Only vs No Demo Negative Controls | Standalone closed-loop execution | **45.15%** (`601/1,331`; Default **46.00%**) vs **0.00%** (`F_rand 0/500`, `E24-B0 no_demo 0/200`) | **+46.00 pp** `[+41.60, +50.60]`, `230W/0L`, `p = 1.2e-69` (Default) | **STRONGLY CONFIRMED** |

### Direct Answer to the Final Research Question

> **“历史无动作标签视频中的局部行为经验，能否帮助机器人完成当前 Demo 没有教会它的操作？”**

**实测给出一个清晰且严格区分条件边界的回答：能力本身已存在（`F: 0.00% → 45.15%`），但现有 `E28-B` Checkpoint 在“局部残缺 Demo 补全（Condition C）”设置下尚未兑现（`16.75% vs 16.45%, p = 0.830`）。**

具体来说，本实验通过 9,786 局真实 MuJoCo 闭环 rollout 与 2×2 因子归因诊断，严格证伪了“离线 MSE 改善自动转化为局部残缺 Demo 闭环恢复”的假设，并精确定位出两个**相互独立、缺一不可的物理与算法机制**：

1. **正向证明（无动作标签视频经验确实携带可执行闭环操作知识）**：在 **Condition F（`F_no_demo_mem_only`，完全移除原始 Demo，`no_demo=True`）** 中，策略仅接收由冻结 E27 从无动作标签 V100 视频库检索的 Top-4 局部行为经验 token，就在 1,331 局真实闭环测试中取得了 **45.15% Pooled SR（Default 46.00%，Shifted 47.40%，Oracle-GT 40.48%，3-Proto Mean 44.63%）**——达到完整 Demo 基线（59.50%）的 **75.9%**，并在 626 局因 Demo 缺失而失败的局中独立完成了 **368/626（58.79%）**。与此同时，同样无 Demo 但接入随机 V100 经验的 `F_rand_no_demo` 为 **0/500（0.00%）**，无 Demo 且无经验的冻结 `E24-B0 no_demo` 为 **0/200（0.00%）**（`F vs F_rand: +46.00 pp, 230W/0L, p = 1.16e-69`）。这证明：**无动作标签视频中的局部行为经验本身已经足够指导机器人完成完整两步物理操作（抓取、搬运与精准释放）**。
2. **负向证明（现有 `E28-B` 在局部残缺 Demo 上为何完全未能恢复，Condition C = 16.75% ≈ B = 16.45%）**：通过 `diag_attribution` 的 2×2 因子对照（Default `n = 500`），我们证明 Condition C 失败同时受制于**两个独立瓶颈**：
   - **瓶颈 1 — 策略条件机制锁死（Training–Inference Regime Lock-In，贡献 `-32.00 pp`）**：即使把与 Condition F **100% 完全相同**的 `e27_direct` 经验张量喂给局部掩码 Demo 策略（`C2_masked_e27_direct`），闭环成功率依然从 **46.00% 暴跌至 14.00%**（`-32.00 pp, p = 8.92e-27`），与 `B (12.80%)` 无显著差异（`p = 0.519`）。根因在于现有 `E28-B` 训练时仅使用**整条 Demo 丢弃（`no_demo=True`, 25%）**而从未见过**局部时间槽掩码**：当仅掩码 30.6% 的 Step-2 交互槽位时，冻结的 `E24-B0` Demo Reader 仍会对未掩码的 Step-1/空闲槽位输出满幅 `z_hat_demo`，把 `IndependentMemoryModule` 锁死在“完整 Demo 微调区间”（相对条件偏移 `rel_cond_delta = 6.0%`，而非无 Demo 时的接管区间 `84.1%`），且学到的 `slot_gamma = +1.013` 反而将经验注意力引向未掩码的旧槽位。
   - **瓶颈 2 — 组合任务盲续接的信息不可指定性（Compositional Goal Specifiability，贡献 `-41.40 pp`）**：即使通过 `no_demo=True` 解除机制锁死（`rel_cond_delta = 80.4%`），使用零偷看盲续接经验的 `F_blind_no_demo` 仍从 **46.00% 跌至 4.60%**（`-41.40 pp, p = 1.34e-52`），尽管其 Step-1 完成率高达 **72.0%**（接近 `F` 的 `77.0%`）。原因是 LIBERO Goal Chain 测试任务是未见的两步组合（Step-1 → Step-2），当整个 Step-2 交互窗口被完全抹除后，仅靠 Step-1 末尾片段在 V100 中向后盲续接（`j_prev + dm`）无法确定测试任务指定的新 Step-2 目标物体与放置位置（`step1_only_timeout = 61.6%`）——尽管离线审计中盲续接具有高达 `0.7709` 的余弦相似度与 `87.8%` 的夹爪相位一致率。

---

## 2. Experimental Protocol, Audit & Integrity Verification

### 2.1 Frozen Model & Offline-Consistent Inference Audit

- **Policy Server**: [cl_server.py](file:///data2/huangxiangyun/project/icl/exp/e28/cl_server.py) (`E28CLBatchedEngine`) invokes the exact same `ExperienceConditionedPolicy.predict_action(...)` forward pass, `IndependentMemoryModule`, and DDIM action-chunk decoding (`ACTION_HORIZON=16`, `EXEC_HORIZON=12`, `BEHAVIOR_STRIDE=16`) as offline E28 evaluation ([eval_readout.py](file:///data2/huangxiangyun/project/icl/exp/e28/eval_readout.py)).
- **Retrieval Bank**: [cl_retrieval.py](file:///data2/huangxiangyun/project/icl/exp/e28/cl_retrieval.py) pre-encoded all 531 test Demos (`100 default + 100 shifted + 331 oracle_gt` = `11,120` stride-16 clips) and ran frozen E27 Coarse-to-Fine retrieval (`M=128` merged `G2 + E26 Compat` candidates → `e27_full/best.pt` reranker) strictly over the **210,701 train-only V100 segments** (zero val/test segments, zero U95 actions, zero Task ID / Layout ID / Query future frames). Saved in [retrieval_audit.json](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/retrieval_audit.json).
- **Demo Masking Protocol (`step2_interact`)**:
  - Detected strictly from video-only frozen S5 Action Proxy gripper-phase probabilities (`gp_prob`: `1=grasp`, `2=close_hold`, `3=release`), masking the contiguous final Grasp → Carry → Release critical interaction window (capped at `≤ 55%` of Demo length, always keeping slot `0` unmasked).
  - Across all 531 test Demos (`default`, `shifted`, `oracle_gt`), an average of **30.6% of Demo slots** (`~6.2 / 20.25` slots) are masked; exact temporal indices `0..M-1` are preserved without any temporal shift (`src_key_padding_mask=S_mask` inside `demo_context`).
  - **Zero-Leakage Hygiene**: `b_mem` is normalized via `base.normalize_z` *first*, and masked slots are explicitly zeroed *after* normalization (`v_demo[S_mask] == 0.0`, `k_demo[S_mask] == 0.0`, `h_mem[S_mask] == 0.0`) so `-z_mean / s_c` never leaks masked behavior statistics.
  - **Strict Zero-Peeking Auto-Retrieval (`e27_blind`, Condition C)**: Unmasked slots retrieve Top-4 V100 segments via frozen E27; masked slots NEVER inspect masked Demo frames/embeddings and instead fill memory via V100 video temporal continuation `min(j_prev + dm, ep_end[j_prev])` from the nearest preceding unmasked slot.
- **Unit Test & Cryptographic Alignment Verification**:
  - [test_e28_cl.py](file:///data2/huangxiangyun/project/icl/exp/e28/tests/test_e28_cl.py): **3/3 passed** — verified bit-exact equivalence between Condition A and `E24-B0` (`max_diff = 0.0`), exact `0.0` output drift when overwriting masked Demo slots with random noise, and exact invariance of `e27_blind` to masked slot contents.
  - **Trial Alignment**: Across all 6 primary conditions × 3 protocols (`1,331` paired trials/condition) and all 3 diagnostic conditions on `default` (`500` paired trials/condition), cryptographic initial-state verification confirmed **`init_sha256_mismatches = 0`**.

### 2.2 Condition Matrix

| Group | Condition Key | Demo Input | Mask Mode | Memory Source | `no_demo` | Role |
|---|---|---|---|---|---|---|
| **Primary** | `A_intact_no_mem` | Intact Demo | `none` | None | `False` | Normal intact-Demo baseline |
| **Primary** | `B_masked_no_mem` | Incomplete Demo | `step2_interact` | None | `False` | Masked Demo baseline |
| **Primary** | `C_masked_e27_blind` | Incomplete Demo | `step2_interact` | Auto-retrieved E27 Top-4 (zero-peek) | `False` | Primary treatment |
| **Primary** | `D_masked_rand_mem` | Incomplete Demo | `step2_interact` | Random V100 Top-4 | `False` | Negative control (random) |
| **Primary** | `E_masked_wrong_task` | Incomplete Demo | `step2_interact` | Wrong-Task Demo E27 Top-4 | `False` | Negative control (wrong task) |
| **Primary** | `F_no_demo_mem_only` | **No Demo** | `none` | E27 Top-4 V100 Memory | `True` | Exploratory Memory-Only |
| **Diag** | `C2_masked_e27_direct` | Incomplete Demo | `step2_interact` | Pre-mask E27 Top-4 (same as F) | `False` | Isolates Regime Lock-In vs Retrieval |
| **Diag** | `F_blind_no_demo` | **No Demo** | `step2_interact` | Zero-peek E27 Blind Top-4 (same as C) | `True` | Isolates Blind Continuation under Takeover |
| **Diag** | `F_rand_no_demo` | **No Demo** | `none` | Random V100 Top-4 | `True` | Negative control for Condition F |

---

## 3. Smoke Test Verification (`smoke_step2`, `default`, `n = 50`)

Before launching the 7,986-trial full evaluation, we executed a 6-condition smoke test (`5` layouts × `10` tasks = `50` paired trials/condition, `0` `init_sha256` mismatches; logs in [smoke_step2/](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/smoke_step2)):

| Condition | Smoke SR (`n=50`) | Step-1 Ever | Step-2 Ever | `step1_only_timeout` | `rel_cond_delta` |
|---|---:|---:|---:|---:|---:|
| `A_intact_no_mem` | **58.0%** (`29/50`) | 88.0% | 62.0% | 14 | 0.0% |
| `B_masked_no_mem` | **14.0%** (`7/50`) | 78.0% | 18.0% | 31 | 0.0% |
| `C_masked_e27_blind` | **20.0%** (`10/50`) | 76.0% | 24.0% | 27 | 5.9% |
| `D_masked_rand_mem` | **14.0%** (`7/50`) | 80.0% | 16.0% | 33 | 6.0% |
| `E_masked_wrong_task` | **12.0%** (`6/50`) | 74.0% | 16.0% | 31 | 10.3% |
| `F_no_demo_mem_only` | **42.0%** (`21/50`) | 82.0% | 48.0% | 18 | **83.5%** |

The smoke test confirmed all pipelines, surgical Step-2 masking (`A 58% → B 14%` while `Step-1` stayed `78%`), and immediately flagged the stark `5.9%` vs `83.5%` conditioning-shift gap between `C` and `F`. Note that the small `+6.0 pp` (`5W/2L`) apparent advantage of `C` over `B` at `n = 50` was pure small-sample noise that vanished at full scale (`n = 1,331`, `+0.30 pp`), underscoring the necessity of full paired evaluation.

---

## 4. Full Paired Closed-Loop Evaluation Results (`n = 1,331 / Condition`)

### 4.1 Main Closed-Loop Success Rates & Server Telemetry

![E28-CL Main Comparison](outputs/figures/cl_fig1_main_comparison.png)

| Condition | Default (`500`) | Shifted (`500`) | Oracle-GT (`331`) | **3-Proto Mean** | **Pooled (`1,331`)** | Masked Slots | Mem Attn `w` | Gate | `rel_cond_delta` | Eff. Exp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Intact Demo (No Mem)** | **60.40%** (`302/500`) | **60.80%** (`304/500`) | **56.19%** (`186/331`) | **59.13%** | **59.50%** (`792/1,331`) | 0.0% | 0.0% | 0.000 | 0.0% | 0.0 |
| **B: Masked Demo (No Mem)** | 12.80% (`64/500`) | 18.60% (`93/500`) | 18.73% (`62/331`) | 16.71% | **16.45%** (`219/1,331`) | 30.6% | 0.0% | 0.000 | 0.0% | 0.0 |
| **C: Masked + E27 Blind Mem** | 14.40% (`72/500`) | 18.00% (`90/500`) | 18.43% (`61/331`) | 16.94% | **16.75%** (`223/1,331`) | 30.6% | 100.0% | 0.443 | **6.0%** | 29.7 |
| **D: Masked + Random Mem** | 13.80% (`69/500`) | 18.60% (`93/500`) | 17.52% (`58/331`) | 16.64% | **16.53%** (`220/1,331`) | 30.6% | 100.0% | 0.444 | **5.9%** | 22.9 |
| **E: Masked + Wrong-Task Mem** | 15.40% (`77/500`) | 17.20% (`86/500`) | 17.82% (`59/331`) | 16.81% | **16.68%** (`222/1,331`) | 30.6% | 100.0% | 0.438 | **9.6%** | 33.7 |
| **F: No Demo + E27 Mem-Only** | **46.00%** (`230/500`) | **47.40%** (`237/500`) | **40.48%** (`134/331`) | **44.63%** | **45.15%** (`601/1,331`) | 0.0% | 100.0% | 0.467 | **84.1%** | 38.8 |

*Reference*: Frozen `E24-B0` on `default` (from [E24 default summary](file:///data2/huangxiangyun/project/icl/exp/e24/outputs/phase_a/eval/C_full_s5_k8/seed42/default/test_summary.json)) is `60.60% (303/500)` — matching Condition A (`60.40%`) within 1 trial (bf16/batch-coalescing nondeterminism). Frozen `E24-B0` on `no_demo` (from [E24 no_demo summary](file:///data2/huangxiangyun/project/icl/exp/e24/outputs/phase_a/eval/C_full_s5_k8/seed42/no_demo/test_summary.json)) is **`0.00% (0/200)`**.

### 4.2 Stage Funnel & Mutually-Exclusive Physical Failure Taxonomy (Pooled `n = 1,331`)

![E28-CL Stage & Failure Breakdown](outputs/figures/cl_fig2_stage_failure_breakdown.png)

| Condition | Grasp / Contact Engage (`1 - NG`) | Step-1 Ever | Step-1 Final | Step-2 Release / Place (`step2_ever`) | **Step-2 \| Step-1** (`S2\|S1`) | **Full Chain SR** | `step1_only_timeout` | `grasped_no_subgoal` | `step1_regressed` | `wrong_task` | `never_grasped` | Mean Steps (Success) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Intact** | 99.0% | 82.6% | 81.4% | **65.2%** | **72.6%** | **59.50%** | 21.7% | 15.7% | 1.2% | 0.9% | 1.0% | 310.6 |
| **B: Masked** | 98.7% | 80.6% | 77.3% | 18.6% | 20.7% | 16.45% | **60.9%** | 17.6% | 3.3% | 0.5% | 1.3% | 334.5 |
| **C: E27 Blind** | 99.0% | 81.1% | 78.1% | 18.5% | 20.7% | 16.75% | **61.4%** | 17.7% | 2.9% | 0.2% | 1.0% | 332.8 |
| **D: Random** | 99.1% | 80.9% | 78.4% | 18.6% | 20.5% | 16.53% | **61.8%** | 17.4% | 2.5% | 0.8% | 0.9% | 325.5 |
| **E: Wrong-Task** | 99.2% | 80.5% | 77.5% | 18.3% | 20.8% | 16.68% | **60.8%** | 17.7% | 3.0% | 1.0% | 0.8% | 327.9 |
| **F: Mem-Only** | 99.2% | 75.5% | 71.5% | **51.0%** | **61.0%** | **45.15%** | **25.7%** | 23.1% | 4.0% | 1.3% | 0.8% | 311.5 |

**Key Physical Observations**:
- **Surgical Masking Validation**: Comparing `A → B`, Step-1 completion barely moves (`82.6% → 80.6%`, `-2.0 pp`), while Step-2 Release/Placement (`step2_ever`) collapses from **65.2% → 18.6%** (`-46.6 pp`), `S2|S1` collapses from **72.6% → 20.7%** (`-51.9 pp`), and `step1_only_timeout` nearly triples (**21.7% → 60.9%**). The robot cleanly executes Step-1, then stalls because the masked Step-2 manipulation knowledge is missing.
- **B, C, D, E Are Physically Indistinguishable**: Across all 6 failure categories and all stage funnel rates (`S1 ≈ 80.5–81.1%`, `S2 ≈ 18.3–18.6%`, `S2|S1 ≈ 20.5–20.8%`, `step1_only_timeout ≈ 60.8–61.8%`), `C`, `D`, and `E` behave almost identically to `B`.
- **Condition F Reconstructs the Entire Grasp → Step-1 → Step-2 Release Pipeline**: With ZERO Demo input, `F` achieves **75.5% Step-1**, **51.0% Step-2 Release/Placement**, **61.0% `S2|S1`**, cuts `step1_only_timeout` from `60.9%` down to **25.7%**, and finishes successful episodes in **311.5 steps** — nearly identical to Intact Demo (`310.6` steps)!

### 4.3 Per-Trial Paired Statistical Tests (10,000-Sample Bootstrap 95% CI & Exact McNemar)

| Contrast | Scope | Delta (pp) | 95% Paired Bootstrap CI | Wins / Losses | Exact McNemar `p` | Interpretation |
|---|---|---:|---:|---:|---:|---|
| **C vs B** | **Pooled (`1,331`)** | **+0.30** | `[-1.73, +2.33]` | `99 / 95` | `0.8295` | **No significant gain** |
| C vs B | Default (`500`) | +1.60 | `[-1.40, +4.60]` | `35 / 27` | `0.3742` | Noise |
| C vs B | Shifted (`500`) | -0.60 | `[-4.20, +3.00]` | `41 / 44` | `0.8284` | Noise |
| C vs B | Oracle-GT (`331`) | -0.30 | `[-4.53, +3.93]` | `23 / 24` | `1.0000` | Noise |
| **C vs D** | **Pooled (`1,331`)** | **+0.23** | `[-1.73, +2.25]` | `91 / 88` | `0.8812` | **No advantage over Random** |
| **C vs E** | **Pooled (`1,331`)** | **+0.08** | `[-1.95, +2.03]` | `95 / 94` | `1.0000` | **No advantage over Wrong-Task** |
| **D vs B** | Pooled (`1,331`) | +0.08 | `[-2.10, +2.25]` | `107 / 106` | `1.0000` | Random memory inert under lock-in |
| **E vs B** | Pooled (`1,331`) | +0.23 | `[-1.73, +2.25]` | `96 / 93` | `0.8844` | Wrong-task memory inert under lock-in |
| **B vs A** | **Pooled (`1,331`)** | **-43.05** | `[-46.06, -39.97]` | `53 / 626` | `3.11e-125` | Massive masking degradation |
| **F vs B** | **Pooled (`1,331`)** | **+28.70** | `[+25.32, +32.16]` | `512 / 130` | `1.73e-54` | Huge Memory-Only advantage over Masked Demo |
| F vs B | Default (`500`) | +33.20 | `[+28.00, +38.60]` | `202 / 36` | `3.27e-29` | Consistent across protocols |
| F vs B | Shifted (`500`) | +28.80 | `[+23.20, +34.60]` | `198 / 54` | `1.69e-20` | Consistent across protocols |
| F vs B | Oracle-GT (`331`) | +21.75 | `[+14.80, +28.70]` | `112 / 40` | `4.37e-09` | Consistent across protocols |
| **F vs A** | **Pooled (`1,331`)** | **-14.35** | `[-17.51, -11.12]` | `157 / 348` | `1.14e-17` | Retains 75.9% of Intact-Demo SR |
| **F vs C** | **Pooled (`1,331`)** | **+28.40** | `[+25.02, +31.78]` | `511 / 133` | `4.02e-53` | Takeover regime crushes partial-mask lock-in |

---

## 5. Recovery Analysis on Mask-Broken Trials (`A = 1 & B = 0`) & Per-Task Breakdown

Out of `792` Intact-Demo successes in Condition A, Demo masking broke **`626` trials (`79.0%` of A-successes)** (`255` Default, `232` Shifted, `139` Oracle-GT).

![E28-CL Per-Task SR and Recovery](outputs/figures/cl_fig3_task_recovery_heatmap.png)

### 5.1 Recovery Rate on `A = 1 & B = 0` Broken Trials

| Condition | Default (`n=255`) | Shifted (`n=232`) | Oracle-GT (`n=139`) | **Pooled (`n=626`)** |
|---|---:|---:|---:|---:|
| **C: Masked + E27 Blind** | 9.8% (`25/255`) | 9.5% (`22/232`) | 10.1% (`14/139`) | **9.74%** (`61/626`) |
| **D: Masked + Random** | 11.4% (`29/255`) | 10.8% (`25/232`) | 9.3% (`13/139`) | **10.70%** (`67/626`) |
| **E: Masked + Wrong-Task** | 7.8% (`20/255`) | 12.9% (`30/232`) | 7.9% (`11/139`) | **9.74%** (`61/626`) |
| **F: No Demo + E27 Mem-Only** | **58.4%** (`149/255`) | **59.0%** (`137/232`) | **59.0%** (`82/139`) | **58.79%** (`368/626`) |

*Critical Audit*: Condition C's `9.74%` recovery on `A=1 & B=0` trials is **identical to Random (`10.70%`) and Wrong-Task (`9.74%`)** — reflecting diffusion-rollout stochasticity under small `~6%` perturbations rather than genuine behavioral repair (confirming `C` also regressed `95` trials where `B` succeeded, netting `99W - 95L = +4` trials out of `1,331`). By contrast, Condition F recovers **58.79% (`368/626`)** consistently across all three protocols (`58.4% / 59.0% / 59.0%`).

### 5.2 Per-Task Pooled SR (`n = 1,331`) & Recovery Rates

| LIBERO Goal Chain Task | A (Intact) | B (Masked) | C (E27 Blind) | D (Rand) | E (Wrong) | **F (Mem-Only)** | Broken (`A=1,B=0`) | Rec. by C | **Rec. by F** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MidDrawer -> CheeseStove` | 72.7% | 4.2% | 3.5% | 3.5% | 2.1% | **63.6%** | 99 | 4.0% | **70.7%** |
| `TopDrawer -> WineCab` | 86.0% | 0.7% | 0.0% | 0.0% | 0.0% | **71.3%** | 128 | 0.0% | **73.4%** |
| `PushPlate -> BowlPlate` | 38.0% | 9.0% | 9.0% | 11.0% | 12.0% | **31.0%** | 32 | 6.2% | 25.0% |
| `BowlPlate -> CheeseBowl` | 14.3% | 16.5% | 21.1% | 24.8% | 29.3% | **19.6%** | 13 | 30.8% | 15.4% |
| `BowlCab -> CheesePlate` | 66.4% | 6.2% | 5.5% | 7.8% | 4.7% | **63.3%** | 79 | 2.5% | **76.0%** |
| `CheesePlate -> BowlCheese` | 52.0% | 20.8% | 23.2% | 25.6% | 19.2% | **38.4%** | 43 | 18.6% | 32.6% |
| `CheeseCab -> WineBowl` | 64.6% | 44.9% | 49.7% | 40.8% | 43.5% | 19.7% | 40 | 45.0% | 32.5% |
| `WineStove -> BowlStove` | 37.1% | 7.9% | 8.6% | 7.9% | 2.9% | **20.7%** | 47 | 17.0% | 25.5% |
| `WineRack -> BowlCab` | 64.7% | 6.9% | 4.3% | 3.5% | 8.6% | **41.4%** | 71 | 4.2% | **47.9%** |
| `StoveOn -> BowlStove` | 87.2% | 41.6% | 36.9% | 36.2% | 40.3% | **74.5%** | 74 | 16.2% | **82.4%** |

Look closely at the hardest Step-2 masking tasks (`TopDrawer -> WineCab`, `MidDrawer -> CheeseStove`, `BowlCab -> CheesePlate`):
- Masking drops `A` from **`86.0% / 72.7% / 66.4%`** down to **`0.7% / 4.2% / 6.2%`** (`B`), and `C` stays stuck at **`0.0% / 3.5% / 5.5%`**.
- Yet `F` (Memory-Only E27, zero Demo) achieves **`71.3% / 63.6% / 63.3%`** — recovering **`73.4% / 70.7% / 76.0%`** of those exact broken trials!

### 5.3 Concrete Case Studies (Audit of Individual Trials)

Across all `1,331` paired trials:
- **Only `18` trials** were solved by `C` while failing `B`, `D`, and `E` (`A=1`), vs **`95` trials** where `C` regressed a trial that `B` passed — confirming no systematic `C`-specific recovery signal.
- **`310` trials** were solved exclusively by `F` while failing **all four** masked-Demo conditions (`B`, `C`, `D`, `E`) after passing `A`.
- **`223` trials** passed `A` but failed `B`, `C`, and `F` (concentrated in tight precision insertion like `CheeseCab -> WineBowl`, where `A = 64.6%` vs `F = 19.7%`, showing that fine object-in-bowl spatial precision still benefits from the exact original Demo).

| Case Category | Protocol / Task / Layout / Donor | A | B | C | D | E | F | Steps (A / C / F) |
|---|---|---|---|---|---|---|---|---|
| **Recovered by F only (`310` cases)** | `default` / `MidDrawer -> CheeseStove` / `L02` / `demo_2` | `success` | `step1_only_timeout` | `step1_only_timeout` | `step1_only_timeout` | `step1_only_timeout` | **`success`** | `270 / 550 / 328` |
| **Recovered by F only** | `default` / `MidDrawer -> CheeseStove` / `L08` / `demo_8` | `success` | `step1_only_timeout` | `step1_only_timeout` | `step1_only_timeout` | `step1_only_timeout` | **`success`** | `294 / 550 / 312` |
| **Recovered by C & F (`18` cases)** | `default` / `BowlCab -> CheesePlate` / `L34` / `demo_4` | `success` | `step1_only_timeout` | **`success`** | `step1_only_timeout` | `step1_only_timeout` | **`success`** | `284 / 376 / 315` |
| **Recovered by C & F** | `default` / `CheesePlate -> BowlCheese` / `L32` / `demo_2` | `success` | `step1_only_timeout` | **`success`** | `step1_only_timeout` | `step1_only_timeout` | **`success`** | `267 / 286 / 318` |
| **Failed C & F (`223` cases)** | `default` / `MidDrawer -> CheeseStove` / `L04` / `demo_4` | `success` | `step1_only_timeout` | `step1_regressed` | `step1_only_timeout` | `step1_only_timeout` | `grasped_no_subgoal` | `333 / 550 / 550` |

---

## 6. Root-Cause Attribution: 2×2 Factorial Decomposition & Offline vs Closed-Loop Gap

Why did **E28 Offline Readout** ([REPORT.md](file:///data2/huangxiangyun/project/icl/exp/e28/REPORT.md)) show a strong advantage for `E28-B` (`MSE10 = 0.0434` vs `0.0480` Demo-Only, and `0.0750` Memory-Only vs `0.1301` Random), yet closed-loop Condition C yielded `+0.30 pp (p = 0.830)` while Condition F achieved `45.15%`?

To eliminate all speculation, we ran a controlled **2×2 Factorial Attribution Suite** on the exact same `default (500)` paired trials (`0` `init_sha256` mismatches; outputs in [diag_attribution/](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/diag_attribution)):

![E28-CL 2x2 Mechanism Attribution](outputs/figures/cl_fig4_mechanism_attribution.png)

### 6.1 2×2 Attribution Matrix (`default`, `n = 500` Paired Trials)

| Policy Conditioning Regime | Random / No Memory | E27 Blind (Zero-Peek) | E27 Direct (Task-Matched V100) |
|---|---:|---:|---:|
| **Partial-Masked Demo (`no_demo=False`, `rel_cond_delta ≈ 6%`)** | `B = 12.80%` / `D = 13.80%` (`S1=80–81%`) | **`C = 14.40%`** (`72/500`, `S1=81.0%`, `rel_d=6.0%`) | **`C2 = 14.00%`** (`70/500`, `S1=81.4%`, `rel_d=6.0%`) |
| **No-Demo Takeover (`no_demo=True`, `rel_cond_delta ≈ 80–84%`)** | **`F_rand = 0.00%`** (`0/500`, `S1=6.6%`, `rel_d=77.4%`) | **`F_blind = 4.60%`** (`23/500`, `S1=72.0%`, `rel_d=80.4%`) | **`F = 46.00%`** (`230/500`, `S1=77.0%`, `rel_d=84.1%`) |

### 6.2 Exact Paired Contrasts Isolating Both Bottlenecks (`default`, `n = 500`)

| Diagnostic Contrast | Delta (pp) | 95% Bootstrap CI | Wins / Losses | Exact McNemar `p` | Mechanism Proven |
|---|---:|---:|---:|---:|---|
| **`F` vs `F_rand`** (`46.00%` vs `0.00%`) | **+46.00** | `[+41.60, +50.60]` | **`230 / 0`** | **`1.16e-69`** | **V100 Experience Tokens carry 100% of F's closed-loop skill** (zero visual-only shortcut) |
| **`F` vs `C2`** (`46.00%` vs `14.00%`) | **+32.00** | `[+26.40, +37.60]` | **`200 / 40`** | **`8.92e-27`** | **Bottleneck 1 — Partial-Demo Regime Lock-In**: identical `e27_direct` memory fails when partial Demo is present! |
| **`C2` vs `C`** (`14.00%` vs `14.40%`) | **-0.40** | `[-3.20, +2.60]` | `25 / 27` | `0.8899` | Under partial-mask lock-in, even perfect retrieval yields zero closed-loop gain |
| **`F` vs `F_blind`** (`46.00%` vs `4.60%`) | **+41.40** | `[+36.80, +46.00]` | **`216 / 9`** | **`1.34e-52`** | **Bottleneck 2 — Compositional Specifiability**: blind continuation from Step-1 cannot specify an unseen Step-2 goal (`S1=72.0%`, `TO=61.6%`) |
| **`F_blind` vs `F_rand`** (`4.60%` vs `0.00%`) | **+4.60** | `[+2.80, +6.60]` | `23 / 0` | `2.38e-07` | Blind continuation still solves Step-1 (`72.0%` vs `6.6%`) and occasional Step-2 overlaps |

### 6.3 Strict Distinction: Offline MSE10 Gains vs Real Closed-Loop SR Gains

1. **Offline Readout (`E28`) tested ONLY two regimes**: (i) **Intact Demo + Memory** (`rel_cond_delta ~ 6%`, gentle residual refinement: `MSE10 0.0480 → 0.0434`), and (ii) **Whole-Demo Dropout `no_demo=True`** (`rel_cond_delta ~ 84%`, full Memory takeover: `MSE10 0.0750` vs `0.1301` Random).
2. **Closed-Loop `F` (`no_demo=True`) stayed IN-DISTRIBUTION with offline training** — and its offline MSE10 separation (`0.0750` vs `0.1301`) translated **dramatically** into real physical closed-loop SR (**`45.15%` Pooled / `46.00%` Default vs `0.00%` Random**!).
3. **Closed-Loop `C` (partial slot-level Demo masking) was OUT-OF-DISTRIBUTION for `E28-B`**:
   - Offline retrieval metrics (`cos = 0.7709`, `87.8%` gripper phase agreement for `e27_blind`) over-predicted closed-loop usefulness because gripper open/close phase similarity does NOT guarantee selecting the right target object/goal in a novel 2-step composition.
   - Internally, `E28-B`'s learned `slot_gamma = +1.0129` coupled Memory attention to `log(w_demo)`, while a full-norm stale `z_hat_demo` kept `IndependentMemoryModule` pinned at `rel_cond_delta = 6.0%`. Thus, even with zero-noise `e27_direct` memory (`C2`), the policy ignored the Experience Memory and repeated the masked Demo failure (`14.00%`).

---

## 7. Scientific Takeaways & Concrete Next Steps (Post-E28-CL)

Without changing any conclusion of E28-CL, our 2×2 diagnosis identifies the exact two requirements for **E29 (True Partial-Demo Experience Completion)**:

1. **Slot-Level Partial Demo Masking During Training (Fixes Bottleneck 1: `-32.0 pp`)**:
   - Train `IndependentMemoryModule` (still with frozen `E24-B0` backbone!) with **mixed slot-level Demo masking** (`0%`, `20–50%` contiguous Grasp/Release window masks, and `100%` whole-Demo dropout), plus an explicit **slot-missing indicator / decoupled `slot_gamma`** so `IndependentMemoryModule` transitions smoothly from `rel_cond_delta ≈ 6%` on intact Demo slots to `rel_cond_delta ≈ 80%` *only* when the query reaches a masked/missing Demo window.
2. **Goal-Preserving Local Masking & Query-Conditioned Retrieval (Fixes Bottleneck 2: `-41.4 pp`)**:
   - Distinguish **missing skill execution** (e.g., masking the Grasp/Release manipulation mechanics while keeping a coarse goal frame, language/goal specification, or pre-/post-interaction anchor) from **missing task specification** (erasing the entire Step-2 sub-task so no zero-peek blind predictor can infer which object to pick next).

---

## 8. Saved Artifacts & Reproducibility Index

- **Codebase**:
  - [cl_retrieval.py](file:///data2/huangxiangyun/project/icl/exp/e28/cl_retrieval.py) — Frozen E27 test-Demo retrieval & V100 bank builder
  - [cl_server.py](file:///data2/huangxiangyun/project/icl/exp/e28/cl_server.py) — Offline-consistent E28-CL batched GPU policy server with zero-leakage masking & telemetry
  - [run_closed_loop.py](file:///data2/huangxiangyun/project/icl/exp/e28/run_closed_loop.py) — Multi-GPU (`A6000/cu118` + `RTX 6000D/sm120`) closed-loop orchestrator
  - [analyze_closed_loop.py](file:///data2/huangxiangyun/project/icl/exp/e28/analyze_closed_loop.py) — Paired bootstrap 95% CI, exact McNemar test, recovery analysis & figure generator
  - [test_e28_cl.py](file:///data2/huangxiangyun/project/icl/exp/e28/tests/test_e28_cl.py) — Unit tests verifying zero-leakage masking, zero-peeking `e27_blind`, and bit-exact Condition A
- **Data, Logs & Structured Results**:
  - Retrieval Audit: [retrieval_audit.json](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/retrieval_audit.json)
  - Smoke Test (`n=50 × 6`): [smoke_step2/](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/smoke_step2)
  - Full Paired Evaluation (`n=1,331 × 6 = 7,986` rollouts, per-trial CSVs, JSONs & server telemetry): [full_eval/](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/full_eval)
  - Full Statistical Analysis JSON: [cl_analysis.json](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/full_eval/cl_analysis.json)
  - 2×2 Attribution Diagnostics (`n=500 × 3 = 1,500` rollouts): [diag_attribution/](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/closed_loop/diag_attribution)
- **Publication Figures**:
  - [cl_fig1_main_comparison.png](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/figures/cl_fig1_main_comparison.png)
  - [cl_fig2_stage_failure_breakdown.png](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/figures/cl_fig2_stage_failure_breakdown.png)
  - [cl_fig3_task_recovery_heatmap.png](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/figures/cl_fig3_task_recovery_heatmap.png)
  - [cl_fig4_mechanism_attribution.png](file:///data2/huangxiangyun/project/icl/exp/e28/outputs/figures/cl_fig4_mechanism_attribution.png)

# D8.1 — Long-Range Context-Assisted Cross-Demo Pairing on Fixed-16 `D3-CellReuse`: Experiment Report

> **Experiment Scope**: Keep `D3-CellReuse` (`42.57M` `D2SpatialBehaviorEncoder`, fixed 16-frame input = `4 s4-frames`, `stride=4`, `W=0`, `32×768` @ `1.25Hz` full token budget, `K_act=8`, `bg_floor=0.05`, `Router K=16`, unmodified LAM / CellReuse / `forward_pred` / Frozen Anchor `E0 sha=7da3f4dfc0de06bb` / `t+16` target / loss weights / `37.54M` downstream Diffusion policy) **100% intact (+0 trainable parameters, +0 auxiliary losses, +0 extra prediction branches)**, and test whether strictly-causal, purely-visual long-range context (`<= 48` raw frames via D4.2 visual boundaries + gradient-free frozen DINO temporal-change descriptors) and parameter-free monotonic temporal alignment (Symmetric-P0 DTW) improve cross-demo donor selection during pretraining without incurring D8's temporal compression loss.
> **Hardware**: Physical GPUs 4 & 5 (`NVIDIA RTX 6000D`, `85.6 GiB`, `EGL 4/5`) and 6 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97.9 GiB`, `EGL 6`), PyTorch `2.8.0+cu128` with `SDPBackend.CUDNN_ATTENTION`.
> **Strict Protocol Invariants**: Zero actions/gripper/Task-ID/simulator-state inputs; strictly causal prefix-only D4.2 boundary detection & context ending at `t_end = min(k_curr + 3, L - 1)` (0.0000 future leakage verified under noise perturbation); clean fallback to pure D3 when context `< 6 s4-frames` or boundary confidence `< 0.45`; context matching completely discarded at export (`encoder_ema.pt` loads directly via unmodified `D3FrozenBehaviorEncoder`); downstream locked to `37,539,051` params (`Q4×4`, `5% S5`, `Uniform`, `H=12`).

---

## 1. Executive Summary & Core Judgments

### Headline Outcomes (`N = 1,000 + CF + NoDemo` Official MuJoCo Closed-Loop)

| Benchmark | `Raw 1.25Hz` (同预算) | `Raw 5Hz` (`4×` tok) | `LAM_Base` (Reuse OFF) | `D3-CellReuse` (Baseline) | `D8-Reuse / D8-Aligned` (var-len) | **`Arm A: D8.1-Context`** (Rigid) | **`Arm B: D8.1-Aligned`** (DTW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Combination (`N=1,000`)** | 36.30% | 44.90% | 38.10% | 44.60% | 31.70% / 35.10% | 32.00% | **44.80%** |
| — Combination `BiB` (`N=300`) | 14.00% | 15.67% | **21.00%** | 13.33% | 6.00% / 11.00% | 13.67% | **21.00%** |
| — Combination `Non-BiB` (`N=700`) | 45.86% | 57.43% | 45.43% | **58.00%** | 42.71% / 45.43% | 39.86% | 55.00% |
| — Combination Post-Grasp `cSR` | 40.29% | 47.82% | 42.38% | 47.20% | 35.18% / 38.19% | 37.69% | **48.17%** |
| **Goal Chain (`N=1,000`)** | 40.60% | 38.40% | 50.20% | **52.70%** | 43.10% / 38.30% | 46.30% | 49.60% |
| — Goal Chain `CF DFR` (`N=500`) | 36.8% | 44.0% | 50.8% | **53.8%** | 43.2% / 38.8% | 48.2% | 51.0% |

### Answers to the 3 Core Judgments

1. **长程上下文是否改善了跨 Demo 局部行为配对？**
   - **是（实时配对阶段与部分 Router 指标明确改善，但单靠纯视觉时序变化特征仍未消除同位置不同容器的混淆）。**
   - 在 Phase 0 的 24 组真实训练 Batch（`6,144` 片段 / `49,152` 活跃格）上，锁定局部优先重排序（`Shortlist M=96`, `rerank_beta=0.75`, `sigma_floor=0.01`, `soft_beta=0.0`，零未来泄露校验通过）以匹配的 donor 变化率（Top-1 `30.7% / 30.9%`, Top-16 `14.8% / 14.7%`）保持零样本 `Soft R² = 0.516` 无损，同时一致提升 6 类物理阶段纯度（`W/T1`: `54.2/62.4% → 56.1/65.5% [Arm A] → 56.2/65.8% [Arm B]`）、3D EE 局部运动方向余弦（`0.387 → 0.423 / 0.427`）、夹爪一致性（`80.7% → 81.9% / 82.0%`）与跨速度阶段纯度（`45.91% → 47.73% / 47.94%`）；在 Stage-1 4K 训练起点上改善幅度更大（`EE Cos`: `0.063 → 0.109 / 0.112`，`StgPur T1`: `23.7% → 28.6% / 29.1%`）。但同位置不同容器（`SameLocDiffCont | SameGL`）仅由 `18.0%` 略降至 `17.3%–17.4%`，训练收敛后的 D6.3 `OppGL` 仍维持在 `39.0%–39.2%`（D3 `38.6%`）。

2. **更好的配对是否真正塑造了导出 Encoder 的 latent space？**
   - **是，且呈现出清晰的分层效应：精细连续运动学明显增强、跨任务语义微幅改善，且表征质量高度依赖单调时间对齐（DTW）。**
   - 导出并彻底丢弃上下文匹配后，双臂的纯局部 Val Reuse 均微幅超越 `D3-CellReuse`（`Soft R²`: `0.4900 → 0.4926 [A] / 0.4920 [B]`，`Gain`: `+0.2988 → +0.3000 / +0.2999`）；D6.1 Unseen-Task 精细执行解码全面超越 D3（`All-8 full Ridge R²`: `0.677 → 0.691 [A] / 0.693 [B]`），尤其 **Arm B (`D8.1-Aligned`)** 将 `BiB descent_vz R²` 由 D3 `0.599`（`LAM_Base 0.625`）大幅提升至 **`0.701`**（`z_op: 0.541 → 0.592`, `z_ctx: 0.566 → 0.736`），并将 `BiB dxy MAE` 降至 **`1.442 cm`**（D3 `1.484 cm`）。
   - 在 D6.3 上，Router（`Bal3 Sw: +0.346 → +0.353 [A] / +0.348 [B]`；`Grp SS_DG T1: 89.49% → 89.83% [A] / 90.77% [B]`）与导出 `z_op`（`Rel DS_SG: 63.76% → 64.00% / 64.11%`，`BiB Exact: 22.26% → 22.35% / 22.72%`，`Bal3 Sw: +1.192 → +1.197 / +1.196`）均呈同向温和提升。但无 DTW 对齐的刚性 3-bin 配对（Arm A）因跨速度相位失配，导致导出表示在下游策略中出现 `NoDemo/Cross` 示范依赖下滑（Chain `3.43x → 2.57x`）与 Chain Attention Sink 激增 `5×`（`0.0028 → 0.0143`）。

3. **是否在保留 D3 精细执行能力的同时，提高 Reuse 相对 `LAM_Base` 的闭环收益？**
   - **彻底避免了 D8 的精细执行退化；在 Combination 上通过 Arm B 显著修复了 D3 的套碗短板并微幅刷新上限；但在 Goal Chain 上未能超越 D3 或扩大相对 `LAM_Base` 的 Reuse 净收益；Arm A 则在双基准均显著回退。**
   - **Combination (`N=1,000`)**：**Arm B (`D8.1-Aligned`)** 达到 **`44.80%`**（`cSR = 48.17%`），较 D8 变长压缩（`31.7% / 35.1%`）大幅回升 `+9.7 to +13.1 pp`，与 `D3-CellReuse`（`44.60%`）总体持平微升（`+0.20 pp, p=0.955`），显著优于 `LAM_Base`（**`+6.70 pp`, `p=8.14e-5`**，略高于 D3 相对 `LAM_Base` 的 `+6.50 pp`）和同预算 `Raw 1.25Hz`（**`+8.50 pp`, `p=2.80e-6`**）。最突出的结构性收益在于：**Arm B 完全消除了 D3 在套碗（`BiB`）上相对 `LAM_Base` 的 `-7.67 pp` 退化**——`BiB SR` 从 D3 `13.33%` 显著跃升 **`+7.67 pp`** 至 **`21.00%`**（`95% CI [+2.33, +13.00]`, `p=0.00762`，追平 `LAM_Base 21.00%`），同时保留了 `Non-BiB` 相对 `LAM_Base` 的 `+9.57 pp` 优势（`55.00% vs 45.43%, p=2.0e-6`）。
   - **Goal Chain (`N=1,000`)**：**Arm B (`D8.1-Aligned`)** 达到 **`49.60%`**（`CF DFR = 51.0%`），较 D8-Aligned（`38.3%`）高 `+11.30 pp`，显著领先同预算 `Raw 1.25Hz`（**`+9.00 pp`, `p=2.13e-6`**）与 4× 预算 `Raw 5Hz`（**`+11.20 pp`, `p=2.13e-10`**），但略低于 `D3-CellReuse`（`52.70%`, `-3.10 pp, p=0.0939`）并与 `LAM_Base`（`50.20%`, `-0.60 pp, p=0.775`）持平，主要受限于 `step1_only_timeout` 上升（`206 → 294`，尽管 `grasped_no_subgoal` 减少 `49` 次 `227 → 178`）。
   - **Arm B vs Arm A（DTW 对齐的独立贡献）**：在完全相同的因果上下文边界、特征与重排序权重下，参数无关的 Symmetric-P0 DTW 对齐带来**高度显著的闭环净增益**——Combination **`+12.80 pp`**（`44.80% vs 32.00%`, `95% CI [+9.60, +15.80]`, **`p=1.48e-15`**，`BiB +7.33 pp [p=0.0046]` / `Non-BiB +15.14 pp [p<1e-10]`）、Goal Chain **`+3.30 pp`**（`49.60% vs 46.30%`, `p=0.082`）。这表明：**在固定 16 帧局部行为上引入长程上下文配对时，刚性时间池化（Arm A）会因跨速度相位错位伤害表征，必须配合单调时间对齐（Arm B）才能无损保留并定向改善精细操作执行。**

---

## 2. Phase 0: D8 遗留核查、零未来泄露校验与真实 Batch 配对诊断

完整原始数据见 [phase0_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/phase0/phase0_diag.json) 与 [causal_d42_context_all.summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/cache/causal_d42_context_all.summary.json)。

### 2.1 D8 实际 `K_act` 配置与末尾释放片段预训练覆盖率核查

1. **D8 实际 `K_act / bg_floor / Router K` 配置**：核查 `exp_d/d8/outputs/pretrain/{d8_lam,d8_reuse,d8_aligned}/seed42/{config.json,encoder_ema.pt,latest_full.pt}` 与 `exp_d/d8/model.py`，确认 D8 实际全部运行于 **`K_act=8, bg_floor=0.05, Router K=16`**（与 `D3-CellReuse` 完全一致）；`exp_d/d8/REPORT.md` 第 79 行所写 `"top-16 active cells"` 系报告文本笔误。D8.1 在代码与断言层严格锁定 `K_act=8, bg_floor=0.05, Router K=16`。
2. **D8 末尾释放片段预训练覆盖率（`valid_m = en_a < ln` vs D3/D8.1 `k_curr <= ln - 5`）**：

| 数据集 / 子集（Val GT） | 轨迹数 | 释放距末尾中位帧 | D8 末尾释放事件覆盖率 | D8 末尾释放被丢弃率 | **D3 / D8.1 末尾释放覆盖率** | D8 释放窗帧覆盖率 (`[t_r-8, t_r+4]`) | **D3 / D8.1 释放窗帧覆盖率** | D8 平均丢弃末尾帧 (占比) | **D3 / D8.1 末尾帧 (占比)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Combination All** | 670 | 13.0f | 1.79% | **98.21%** | **99.85%** | 8.21% | **99.77%** | 26.68f (16.1%) | **2.43f (1.5%)** |
| — Combination **`BiB`** | 80 | 14.0f | **0.00%** | **100.00%** | **100.00%** | 10.48% | **100.00%** | 31.26f (16.5%) | **2.66f (1.4%)** |
| — Combination `Non-BiB` | 590 | 13.0f | 2.03% | 97.97% | **99.83%** | 7.90% | **99.73%** | 26.06f (16.0%) | **2.40f (1.5%)** |
| **Goal Chain All** | 1,534 | 24.0f | 28.42% | **71.58%** | **99.87%** | 35.49% | **99.91%** | 31.03f (14.6%) | **2.47f (1.2%)** |

> **关键发现**：D8 为确保未来目标 `clip_fut` 严格在段后而设置 `valid_m = en_a < ln`，直接导致每条轨迹的最后一个变长段（平均 `27–31` 原始帧）被整段剔除出预训练。由于 Combination 释放发生在距末尾中位 `13–14` 帧，D8 预训练**从未见过 `98.21%` 的 Combination 释放事件（以及 `100.00%` 的 BiB 释放事件！）**和 `71.58%` 的 Goal Chain 末尾释放事件；D8.1 恢复固定 16 帧采样后立即将覆盖率恢复至 **`99.85%–100.00%`**。

### 2.2 严格因果 D4.2 上下文缓存与零未来泄露校验

- 复用 D8 已验证的 D4.2 参数（`w_cam0=0.325, w_cam1=0.325, w_dwell=0.350, scales=(2,3,4), z_thresh=0.15, min_dist=4, margin=4, max_peaks=16, max_seg_s4=12`），但对每个固定 16 帧块 `[k_curr .. k_curr+3]`（`t_end = min(k_curr+3, L-1)`, 前缀长 `P = t_end + 1`）**仅在严格因果前缀 `ep_feats[:P]` 上运行检测**（含 `_znorm_interior` 与峰值 NMS）。
- **零未来泄露实测校验**：在 `test_d81_core.py`（合成轨迹）与 `phase0_diag.py`（20 条真实 LIBERO-Gen 训练轨迹）上对所有 `>= P` 未来帧注入 `N(0, 50²)` 强噪声，因果边界 `a_ctx` 差异严格为 **`0`**、Arm A/B 兼容性矩阵差异严格为 **`0.0`**。
- **因果跨度模式对比（24 真实训练 Batch）**：`clamp` 模式（`mean_ctx = 7.40 s4 = 29.6f`, `median = 7.0 s4`, `p95 = 12.0 s4 = 48f`, `active = 70.0%`, 不足 `<6 s4` 或置信度 `<0.45` 回退 D3 比例 `30.0%`）的因果段纯度（`kin_stage = 81.15%`, `macro_stage = 92.38%`）略优于 `vsplit`（`81.05% / 92.36%`, `mean = 7.14 s4`），故锁定 `clamp` 模式构建全量缓存 [causal_d42_context_all.npz](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/cache/causal_d42_context_all.npz)（`23,310` 条轨迹，`3.89 MB`）。

### 2.3 真实训练 Batch 配对诊断（`24 Batches × B=256 = 6,144` 片段 / `49,152` 活跃格）

在收敛的 `D3-CellReuse 16K EMA` 与预训练起点 `Stage-1 4K` 上对比 D3、Arm A (`D8.1-Context`, 刚性 3-bin 时序变化汇总) 与 Arm B (`D8.1-Aligned`, 参数无关 Symmetric-P0 DTW，`M=96, beta=0.75, sigma_floor=0.01, soft_beta=0.0`)：

| Checkpoint / 配置 | Donor 变化 `T1 / T16` | 有效候选覆盖 `EffCov` | 阶段纯度 `W / T1` | 局部 3D EE 余弦 `W` | 夹爪一致 `W` | 跨速度阶段纯度 `xSpdStg` | Combo `SLSame / SLDiff` (`Diff\|SL`) | BiB `SameBiB / SLDiff` | 释放 `\|Δvz\|` (cm/s) | 零样本 `Soft R²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D3 16K** — `D3 Baseline` | 0.0 / 0.0% | 0.943 | 54.2 / 62.4% | 0.387 | 80.7% | 45.91% | 12.15 / 2.44% (18.0%) | 13.1 / 9.5% | 4.97 | 0.516 |
| **D3 16K** — `Arm A (D8.1-Context)` | 30.7 / 14.8% | 0.939 | 56.1 / 65.5% | 0.423 | 81.9% | 47.73% | 12.69 / 2.50% (**17.3%**) | 13.3 / 9.8% | **4.83** | 0.516 |
| **D3 16K** — `Arm B (D8.1-Aligned)` | 30.9 / 14.7% | 0.939 | **56.2 / 65.8%** | **0.427** | **82.0%** | **47.94%** | **12.95** / 2.59% (17.4%) | **13.6** / 10.2% | **4.83** | 0.516 |
| **Stage1 4K** — `D3 Baseline` | 0.0 / 0.0% | — | 23.7 / 23.7% | 0.063 | 49.4% | 21.64% | — / 0.56% (16.4%) | 3.2 / 2.8% | 7.03 | -0.475 |
| **Stage1 4K** — `Arm A (D8.1-Context)` | 24.5 / 15.1% | — | 25.9 / 28.6% | 0.109 | 51.1% | 23.33% | — / 0.59% (**15.4%**) | 2.9 / 2.8% | **6.83** | -0.475 |
| **Stage1 4K** — `Arm B (D8.1-Aligned)` | 25.4 / 15.5% | — | **26.2 / 29.1%** | **0.112** | **51.3%** | **23.60%** | — / 0.63% (15.8%) | 2.9 / 3.0% | 6.87 | -0.475 |

---

## 3. Phase 1: 预训练计算开销与纯局部验证集指标（`4K → 16K`）

双臂均从与 `D3-CellReuse` 完全相同的 `stage1_4000.pt`（冻结 Anchor `E0 sha=7da3f4dfc0de06bb`, `target_y_rms=0.725291`）、相同随机采样与 `seed=42` 数据流、相同 Anchor 梯度校准日程 `{4250, 5000, 8500}` 训练 12K 步至 16K，并严格保持 `0` 新增可训练参数。

| 变体 | GPU | Enc / Total Params | 吞吐 (`it/s`) | 单步耗时 (`ms`) | 12K 总耗时 (`s`) | 峰值显存 (`GiB`) | 导出 Chunks (`1.25Hz`) | Pure-Local Val `Soft / Self / Null / Shuf R²` | Val `Gain > Null` | `z_op` `eRank / Aniso` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D3-CellReuse` | RTX 6000D | 42.57M / 53.93M | 4.06 | 246.3 | 3,030.4 | 60.20 | 62,583 (3.08 GB) | 0.4900 / 0.4390 / 0.2522 / 0.1918 | +0.29880 | 152.37 / 0.2733 |
| **`Arm A: D8.1-Context`** | RTX 6000D (GPU 4) | 42.57M / 53.93M (+0) | 3.96 | 252.5 (+2.5%) | 3,127.2 | 60.31 (+0.11) | 62,583 (3.08 GB) | **0.4926** / 0.4403 / 0.2536 / 0.1919 | **+0.30005** | **153.07 / 0.2682** |
| **`Arm B: D8.1-Aligned`** | RTX PRO 6000 (GPU 6) | 42.57M / 53.93M (+0) | 4.29 | 233.1 | 2,924.1 | 60.31 (+0.11) | 62,583 (3.08 GB) | **0.4920** / **0.4405** / 0.2532 / 0.1934 | **+0.29989** | 151.86 / 0.2715 |

> 相比 D8 变长编码增加 `+80%` 预训练时间与 `+10.7 GiB` 显存，D8.1 的无梯度上下文配对在同卡（RTX 6000D）上仅增加 **`+2.5%`** 步时与 **`+0.11 GiB`** 显存，且导出产物与 D3 接口逐比特兼容。

---

## 4. Phase 2A: 离线表征、D6.3（Router vs 导出 `z_op`）与 D6.1 诊断

全部诊断复用只读 D6.1 / D6.3 缓存，由 [eval_diagnostics.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/eval_diagnostics.py) 产出并汇总于 `exp_d/d8_1/outputs/diagnostics/`。

### 4.1 D6.3 跨任务复用与阶段切换（分别报告纯局部 `Router` 与实际导出 `z_op` / `full`）

| 模型 | 通道 | Grp `SS_DG` `W / T1` (`Stg`) | Rel `DS_SG` `W / T1` (`Stg`) | BiB `Exact` `W / T1` | BiB `SameBiB` | BiB `OppGL` ↓ | Bal3 `SwScore` | Bal3 `Strict / Rob Flip` | NatAll `SwScore` | Part 3D `BiB Exact vs Opp` (`p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` | `raw_cos` | 94.51 / 96.67% (58.7%) | 43.28 / 48.12% (39.9%) | 18.64 / 27.83% | 24.3% | 26.29% | +0.677 | 77.1 / 68.1% | +1.231 | — |
| `LAM_Base` | `z_op_cos` | 94.31 / 97.09% (75.0%) | 56.78 / 62.14% (53.1%) | 22.38 / 39.57% | 24.7% | 37.90% | +0.988 | 86.7 / 80.5% | +1.374 | — |
| `D3-CellReuse` | **`router`** | **59.14** / 89.49% (51.4%) | 34.45 / 54.44% (60.9%) | **9.51 / 21.74%** | 22.4% | **25.14%** | +0.346 | 81.1 / 58.5% | **+0.773** | +0.0218 vs +0.0244 (`0.054`) |
| **`Arm A: D8.1-Context`** | **`router`** | 57.38 / 89.83% (52.5%) | **34.82 / 55.81%** (59.2%) | 7.73 / 15.22% | 20.5% | 25.25% | **+0.353** | **81.3 / 62.1%** | +0.720 | +0.0255 vs +0.0304 (`0.117`) |
| **`Arm B: D8.1-Aligned`** | **`router`** | 58.27 / **90.77%** (**52.9%**) | 33.24 / 53.68% (59.9%) | 8.93 / 19.57% | **22.6%** | 25.92% | +0.348 | 80.6 / 59.2% | +0.713 | **+0.0302** vs +0.0382 (`0.299`) |
| `D3-CellReuse` | **`z_op_cos`** | 96.78 / 97.35% (79.2%) | 63.76 / **67.26%** (66.6%) | 22.26 / 35.22% | 24.0% | **38.60%** | +1.192 | 89.9 / **86.7%** | +1.488 | — |
| **`Arm A: D8.1-Context`** | **`z_op_cos`** | 96.75 / **97.44%** (79.2%) | 64.00 / 66.24% (**67.0%**) | 22.35 / 34.35% | 24.3% | 39.01% | **+1.197** | **90.0** / 86.4% | **+1.492** | — |
| **`Arm B: D8.1-Aligned`** | **`z_op_cos`** | **96.80** / 96.92% (79.1%) | **64.11** / 66.58% (66.8%) | **22.72 / 35.22%** | **24.6%** | 39.20% | +1.196 | 89.6 / 86.5% | **+1.492** | — |
| `D3-CellReuse` | `full_cos` | 96.73 / 97.52% (78.7%) | 63.94 / 67.26% (66.1%) | 21.96 / 35.22% | 23.6% | 38.94% | +1.165 | 90.2 / 86.3% | +1.487 | — |
| **`Arm A: D8.1-Context`** | `full_cos` | 96.71 / 97.35% (78.6%) | 64.06 / 66.15% (66.3%) | 22.02 / 34.78% | 23.8% | 39.33% | **+1.169** | 90.0 / 86.5% | +1.489 | — |
| **`Arm B: D8.1-Aligned`** | `full_cos` | 96.73 / 97.35% (78.6%) | **64.14** / 66.67% (66.4%) | **22.21 / 35.22%** | **23.9%** | 39.68% | +1.164 | 90.0 / 86.5% | **+1.491** | — |

### 4.2 D6.1 精细执行属性解码、同位置跨容器探测与标准运动学探测

| 模型 | D6.1 All-8 `full` (`z_op` / `z_ctx`) ↑ | D6.1 `BiB descent_vz R²` `full` (`z_op` / `z_ctx`) ↑ | D6.1 `BiB dxy MAE` `full` (`z_ctx`) ↓ | D6.1 `WithinTask` / `RelMomRes` (`full`) | 10-Loc 容器 AUROC `z_op_g` / `full_g` / `router_q` | Chain `full` `xSc mAP` / `xObj mAP` / `Stg F1` | Chain `xPos mAP` (`fixed`) / `SameBG Margin` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` | 0.425 (—) | 0.250 (—) | 1.828 cm | 0.724 / 0.324 | — / 0.9956 / — | — | — |
| `LAM_Base` | 0.564 (0.537 / 0.543) | 0.625 (0.599 / 0.609) | 1.766 (1.683) cm | 0.821 / 0.311 | 0.9485 / 0.9886 / — | — | — |
| `D3-CellReuse` | 0.677 (0.632 / 0.654) | 0.599 (0.541 / 0.566) | 1.484 (1.478) cm | 0.844 / 0.236 | **0.9558 / 0.9914 / 0.8933** | 45.76 / 43.71% / 76.68% | 37.36% / 0.0389 |
| **`Arm A: D8.1-Context`** | 0.691 (0.635 / 0.661) | 0.653 (0.545 / 0.659) | 1.587 (1.694) cm | **0.847** / 0.229 | 0.9533 / 0.9900 / 0.8721 | **46.31 / 44.55%** / 77.20% | **37.87%** / 0.0384 |
| **`Arm B: D8.1-Aligned`** | **0.693 (0.640 / 0.677)** | **0.701 (0.592 / 0.736)** | **1.442 (1.293) cm** | 0.846 / 0.231 | 0.9511 / 0.9903 / 0.8819 | 46.19 / 44.37% / **77.69%** | 37.84% / **0.0392** |

> **关键机制发现**：相比 `Arm A`，**Arm B (`D8.1-Aligned`)** 不仅在 `All-8` 精细运动学全面占优，更在套碗下降动力学上出现明显跃升：`BiB descent_vz R²` 从 D3 `0.599`（Arm A `0.653`）升至 **`0.701`**（`z_ctx` 达 `0.736`，`z_op` 追平 `LAM_Base`），`BiB dxy MAE` 从 `1.484 cm`（Arm A `1.587 cm`）降至 **`1.442 cm`**（`z_ctx 1.293 cm`），与下游 `BiB` 闭环从 `13.33% → 21.00%` 的修复精确对应。

---

## 5. Phase 2B: 下游 5% S5 策略训练（严格 `37.54M` Diffusion, `Q4×4, Uniform, H=12`）

全部 4 组策略（`37,539,051` 可训练参数）均 **4/4 通过 Gate 2**：

| 基准 | 模型 | Best Step | Best Val Cross `MSE10` ↓ | `Wrong/Cross` ↑ (`≥1.25x`) | `NoDemo/Cross` ↑ | `Grip Acc` ↑ | `Val max_w` | `Val Sink` ↓ (`≤0.55`) | Gate 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Combination | `LAM_Base` | 20,000 | 0.02702 | 1.812x | 2.860x | 94.51% | 0.2663 | 0.0021 | PASS |
| Combination | `D3-CellReuse` | 16,000 | 0.02577 | 1.878x | **3.428x** | 94.71% | 0.2146 | **0.0012** | PASS |
| Combination | **`Arm A: D8.1-Context`** | 20,000 | 0.02548 | **1.903x** | 3.160x | 94.85% | 0.2126 | 0.0013 | PASS |
| Combination | **`Arm B: D8.1-Aligned`** | 16,000 | **0.02522** | 1.859x | 3.362x | **94.90%** | 0.2328 | 0.0014 | PASS |
| Goal Chain | `LAM_Base` | 26,810 | 0.02058 | 1.403x | 2.662x | 96.01% | 0.1778 | 0.0029 | PASS |
| Goal Chain | `D3-CellReuse` | 24,129 | 0.01941 | 1.474x | **3.433x** | 96.28% | 0.1834 | **0.0028** | PASS |
| Goal Chain | **`Arm A: D8.1-Context`** | 29,491 | **0.01900** | **1.478x** | **2.572x** | **96.36%** | 0.1807 | **0.0143** | PASS |
| Goal Chain | **`Arm B: D8.1-Aligned`** | 26,810 | 0.02026 | 1.409x | 3.315x | 96.08% | 0.1802 | 0.0032 | PASS |

> **关键离线预警信号**：尽管 `Arm A` 取得了最低的离线 BC `MSE10`，但其在两个基准上均表现出更低的 `NoDemo/Cross` 示范依赖度（Combo `3.16x vs 3.43x / 3.36x`；Chain **`2.57x` vs `3.43x / 3.31x`**），且 Goal Chain `Val Sink` 激增 `5×`（`0.0143 vs 0.0028 / 0.0032`），与在线闭环的显著回退高度一致。

---

## 6. Phase 2C: 官方 MuJoCo 闭环评测（`N = 1,000 + CF + NoDemo`）

全部评测均验证在线与缓存一致性误差 `cache_parity_max_diff <= 0.0011`，完整统计见 [d81_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/d81_summary.json)。

### 6.1 Combination Unseen-10（`N = 1,000` Default+Shifted, `CF = 200`, `NoDemo = 200`）

| 模型 | `N=1,000` SR | Default (500) | Shifted (500) | 抓后 `cSR` | 套碗 `BiB` SR (300) | `BiB cSR` | 非套碗 `Non-BiB` SR (700) | `Non-BiB cSR` | `CF` (200) | `NoDemo` (200) | 失败: `wp / ng / wb` | Online Sink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` (同预算) | 36.30% | 35.4% | 37.2% | 40.29% | 14.00% | 14.00% | 45.86% | 53.41% | 0.0% | 0.0% | 527 / 99 / 11 | 0.0261 |
| `Raw 5Hz` (`4×` tok) | **44.90%** | 45.0% | **44.8%** | 47.82% | 15.67% | 16.10% | 57.43% | 62.13% | 1.5% | 0.0% | 473 / 61 / 17 | 0.0031 |
| `LAM_Base` | 38.10% | 36.6% | 39.6% | 42.38% | **21.00%** | **21.80%** | 45.43% | 52.13% | 1.5% | 0.0% | 501 / 101 / 17 | 0.0020 |
| `D3-CellReuse` | 44.60% | **48.2%** | 41.0% | 47.20% | 13.33% | 13.47% | **58.00%** | **62.65%** | 1.0% | 0.0% | 485 / **55** / 14 | 0.0012 |
| **`Arm A: D8.1-Context`** | 32.00% | 31.0% | 33.0% | 37.69% | 13.67% | 13.67% | 39.86% | 50.82% | 2.0% | 0.0% | 514 / 151 / 15 | 0.0012 |
| **`Arm B: D8.1-Aligned`** | **44.80%** | 46.4% | 43.2% | **48.17%** | **21.00%** | 21.07% | 55.00% | 61.01% | 4.0% | 0.0% | **475** / 70 / **7** | 0.0014 |

#### Combination 逐任务 Pooled SR（`N = 100` / 任务）

| Unseen-10 任务 | BiB? | `Raw 1.25Hz` | `LAM_Base` | `D3-CellReuse` | **`Arm A`** | **`Arm B`** |
|---|---|---:|---:|---:|---:|---:|
| `...from_table_center...on_the_cookie_box` | N | 38.0% | 33.0% | 41.0% | 26.0% | **43.0%** |
| `...in_the_top_drawer...on_the_plate` | N | 40.0% | 65.0% | **71.0%** | 35.0% | 49.0% |
| `...next_to_the_cookie_box...in_the_black_bowl_next_to_the_ramekin` | **Y** | 2.0% | 1.0% | 1.0% | 0.0% | 0.0% |
| `...next_to_the_plate...on_the_stove` | N | 43.0% | 63.0% | **70.0%** | 22.0% | 62.0% |
| `...on_the_cookie_box...in_the_black_bowl_on_the_wooden_cabinet` | **Y** | 30.0% | 21.0% | 17.0% | 27.0% | **43.0%** |
| `...on_the_cookie_box...on_the_wooden_cabinet` | N | 81.0% | 61.0% | 90.0% | 93.0% | **96.0%** |
| `...on_the_plate...in_the_black_bowl_on_the_table_center` | **Y** | 10.0% | **41.0%** | 22.0% | 14.0% | 20.0% |
| `...on_the_plate...on_the_table_center` | N | 23.0% | 2.0% | **44.0%** | 17.0% | 13.0% |
| `...on_the_stove...on_the_ramekin` | N | **48.0%** | 9.0% | 30.0% | 9.0% | 36.0% |
| `...on_the_wooden_cabinet...between_the_plate_and_the_ramekin` | N | 48.0% | 85.0% | 60.0% | 77.0% | **86.0%** |

### 6.2 Goal Chain（`N = 1,000` Default+Shifted, `CF = 500`, `NoDemo = 200`）

| 模型 | `N=1,000` SR | Default (500) | Shifted (500) | `CF DFR` (500) | `CF Orig` | `NoDemo` (200) | 抓后 `cSR` | `s1_to` | `g_nosg` | `s1_reg` | `ng` | `wrong_t` | Online Sink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Raw 1.25Hz` (同预算) | 40.60% | 40.6% | 40.6% | 36.8% | 0.0% | 0.0% | 41.18% | 255 | 302 | 23 | 14 | 0 | 0.0037 |
| `Raw 5Hz` (`4×` tok) | 38.40% | 39.4% | 37.4% | 44.0% | 0.2% | 0.0% | 38.91% | 208 | 369 | 24 | 13 | 2 | 0.0006 |
| `LAM_Base` | 50.20% | 51.0% | 49.4% | 50.8% | 0.0% | 0.0% | 50.76% | 253 | 199 | 35 | 11 | 0 | 0.0023 |
| `D3-CellReuse` | **52.70%** | **53.4%** | **52.0%** | **53.8%** | 0.0% | 0.0% | **53.02%** | **206** | 227 | 30 | **6** | 4 | 0.0024 |
| **`Arm A: D8.1-Context`** | 46.30% | 46.6% | 46.0% | 48.2% | 0.0% | 0.0% | 46.96% | 313 | **178** | 32 | 14 | 0 | **0.0117** |
| **`Arm B: D8.1-Aligned`** | 49.60% | 51.0% | 48.2% | 51.0% | 0.0% | 0.0% | 49.90% | 294 | **178** | **24** | **6** | 2 | 0.0024 |

#### Goal Chain 逐任务 Pooled SR（`N = 100` / 任务）

| Goal Chain 任务 | `Raw 1.25Hz` | `LAM_Base` | `D3-CellReuse` | **`Arm A`** | **`Arm B`** |
|---|---:|---:|---:|---:|---:|
| `open_middle_drawer ... cream_cheese_on_stove` | 71.0% | 77.0% | 68.0% | **79.0%** | 70.0% |
| `open_top_drawer ... wine_bottle_on_cabinet` | 55.0% | 58.0% | **66.0%** | 65.0% | 43.0% |
| `push_plate_to_front ... bowl_on_plate` | 0.0% | 1.0% | 0.0% | 0.0% | 0.0% |
| `put_bowl_on_plate ... cream_cheese_in_bowl` | 1.0% | 1.0% | 1.0% | 0.0% | **5.0%** |
| `put_bowl_on_cabinet ... cream_cheese_on_plate` | 55.0% | **69.0%** | 30.0% | 13.0% | 46.0% |
| `put_cream_cheese_on_plate ... bowl_on_cream_cheese` | 58.0% | 46.0% | **61.0%** | 48.0% | 41.0% |
| `put_cream_cheese_on_cabinet ... wine_bottle_in_bowl` | 27.0% | 58.0% | 60.0% | 37.0% | **65.0%** |
| `put_wine_bottle_in_front ... bowl_on_stove` | 11.0% | 40.0% | **74.0%** | **74.0%** | 64.0% |
| `put_wine_bottle_on_rack ... bowl_on_cabinet` | 35.0% | 67.0% | **72.0%** | **72.0%** | **72.0%** |
| `turn_on_stove ... bowl_on_stove` | 93.0% | 85.0% | **95.0%** | 75.0% | 90.0% |

### 6.3 全套配对统计显著性（`N = 1,000`, Exact Two-Sided McNemar & 10,000-Resample 95% Bootstrap CI）

| 基准 | 对比项 (`A vs B`) | `SR_A` | `SR_B` | `Δ (pp)` | 95% Bootstrap CI | `n10 / n01` | Exact McNemar `p` | Combo `BiB` / `Non-BiB` `Δ` (`p`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Combo** | **`Arm B` vs `Arm A` (DTW 净增益)** | 44.80% | 32.00% | **+12.80** | `[+9.60, +15.80]` | 196 / 68 | **1.48e-15** | **`BiB +7.33 (0.0046)` / `NonBiB +15.14 (<1e-10)`** |
| **Combo** | **`Arm B` vs `D3-CellReuse`** | 44.80% | 44.60% | +0.20 | `[-3.20, +3.70]` | 159 / 157 | 0.9552 | **`BiB +7.67 (0.0076)`** / `NonBiB -3.00 (0.203)` |
| **Combo** | **`Arm B` vs `LAM_Base`** | 44.80% | 38.10% | **+6.70** | `[+3.40, +10.00]` | 175 / 108 | **8.14e-5** | `BiB +0.00 (1.000)` / **`NonBiB +9.57 (2.0e-6)`** |
| **Combo** | **`Arm B` vs `Raw 1.25Hz` (同预算)** | 44.80% | 36.30% | **+8.50** | `[+5.00, +11.90]` | 205 / 120 | **2.80e-6** | **`BiB +7.00 (0.0186)` / `NonBiB +9.14 (6.7e-5)`** |
| **Combo** | `Arm B` vs `Raw 5Hz` (`4×` tok) | 44.80% | 44.90% | -0.10 | `[-3.40, +3.10]` | 141 / 142 | 1.0000 | `BiB +5.33 (0.0599)` / `NonBiB -2.43 (0.280)` |
| **Combo** | `Arm A` vs `D3-CellReuse` | 32.00% | 44.60% | **-12.60** | `[-15.90, -9.20]` | 92 / 218 | **6.03e-13** | `BiB +0.33 (1.000)` / **`NonBiB -18.14 (<1e-10)`** |
| **Combo** | `Arm A` vs `LAM_Base` | 32.00% | 38.10% | **-6.10** | `[-9.40, -2.70]` | 119 / 180 | **0.00050** | `BiB -7.33 (0.0128)` / `NonBiB -5.57 (0.0115)` |
| **Combo** | `Arm A` vs `Raw 1.25Hz` (同预算) | 32.00% | 36.30% | **-4.30** | `[-7.80, -0.80]` | 136 / 179 | **0.0178** | `BiB -0.33 (1.000)` / `NonBiB -6.00 (0.0100)` |
| *Combo Ref* | `D3-CellReuse` vs `LAM_Base` | 44.60% | 38.10% | **+6.50** | `[+3.20, +9.90]` | 186 / 121 | **0.00025** | **`BiB -7.67 (0.0052)`** / `NonBiB +12.57 (<1e-10)` |
| **Chain** | **`Arm B` vs `Arm A` (DTW 净增益)** | 49.60% | 46.30% | +3.30 | `[-0.30, +6.80]` | 186 / 153 | 0.0821 | — |
| **Chain** | **`Arm B` vs `D3-CellReuse`** | 49.60% | 52.70% | -3.10 | `[-6.60, +0.40]` | 145 / 176 | 0.0939 | — |
| **Chain** | **`Arm B` vs `LAM_Base`** | 49.60% | 50.20% | -0.60 | `[-4.00, +2.80]` | 150 / 156 | 0.7751 | — |
| **Chain** | **`Arm B` vs `Raw 1.25Hz` (同预算)** | 49.60% | 40.60% | **+9.00** | `[+5.30, +12.60]` | 223 / 133 | **2.13e-6** | — |
| **Chain** | `Arm B` vs `Raw 5Hz` (`4×` tok) | 49.60% | 38.40% | **+11.20** | `[+7.80, +14.60]` | 212 / 100 | **2.13e-10** | — |
| **Chain** | `Arm A` vs `D3-CellReuse` | 46.30% | 52.70% | **-6.40** | `[-9.70, -3.10]` | 118 / 182 | **0.00026** | — |
| **Chain** | `Arm A` vs `LAM_Base` | 46.30% | 50.20% | **-3.90** | `[-7.40, -0.30]` | 147 / 186 | **0.0372** | — |
| **Chain** | `Arm A` vs `Raw 1.25Hz` (同预算) | 46.30% | 40.60% | **+5.70** | `[+2.00, +9.40]` | 210 / 153 | **0.00324** | — |
| *Chain Ref* | `D3-CellReuse` vs `LAM_Base` | 52.70% | 50.20% | +2.50 | `[-1.10, +6.10]` | 179 / 154 | 0.1884 | — |

---

## 7. 机理分析与核心启示

1. **为什么 D8.1-Aligned 彻底消除了 D8 的闭环崩溃，并定向修复了 D3 的套碗（`BiB`）短板？**
   - **恢复固定 16 帧（`1.25Hz`）+ 99.9% 末尾释放覆盖**：保持了 `H=12` 闭环所需的亚秒级轨迹分辨率与完整示范时间-索引对齐，同时将 D8 丢失的 `100%` BiB 末尾释放段重新纳入预训练。
   - **DTW 对齐改善下降与精密放置表征**：相比 D3 仅按局部 16 帧配对、在释放下降阶段混入不同下降速率的供体，Arm B 利用最长 48 帧的因果阶段轨迹做参数无关单调时间对齐（Symmetric-P0 DTW），在不压缩输出、不增加参数的前提下，将 D6.1 `BiB descent_vz R²` 由 `0.599` 推高至 **`0.701`**（`z_op: 0.541 → 0.592`, `z_ctx: 0.566 → 0.736`）、`BiB dxy MAE` 降至 `1.442 cm`，直接转化为 Combination 闭环上 **`BiB +7.67 pp (p=0.0076)`** 与 `wb` 减半（`14 → 7`）、`cSR` 提升至 `48.17%`。

2. **为什么 Arm A (`D8.1-Context`, 刚性 3-bin) 出现显著退化，而 Arm B (`D8.1-Aligned`, DTW) 领先 Arm A 高达 `+12.80 pp`？**
   - 因果阶段长度在 `16..48` 原始帧之间跨度达 `3×`，且不同示范的执行节奏非均匀。Arm A 的刚性 3-bin 均匀汇总在两段速度/节奏不同的轨迹之间会强行把不同子阶段拼到一起重排 Top-16（导致 `D6.3 Router` 在 `Grp SS_DG W: 59.1% → 57.4%`、`BiB Exact T1: 21.7% → 15.2%`、`Router Container AUROC: 0.893 → 0.872` 全面劣化）。
   - 这种跨速度相位失配通过 Reuse 梯度回传进局部 16 帧 `z_op`，虽然在离线单步拟合（Val BC `MSE10`）上不明显，但在下游闭环中表现为示范依赖减弱（`NoDemo/Cross`: Combo `3.43x → 3.16x`, Chain `3.43x → 2.57x`）、Chain `Sink` 升高 `5×`（`0.0028 → 0.0143`），以及 Combination 抓取前接近失稳（`ng` 从 `55` 激增至 `151`）。加入单调 DTW 对齐（Arm B）彻底消除了这些症状（`ng: 151 → 70`, Chain `Sink: 0.0143 → 0.0032`, `NoDemo/Cross: 2.57x → 3.31x`）。

3. **为什么 D8.1-Aligned 在 Goal Chain 上仍未超越 D3（`49.60% vs 52.70%, p=0.094`），且未解决同位置跨容器混淆？**
   - **纯视觉帧差上下文的物理上限**：帧差特征天然消除了静态背景，能清晰刻画运动方向与阶段进程（故明显改善 `EE Cos`、`descent_vz` 与跨速度配对），但在同位置不同容器的静态外观辨识上仍显不足（`OppGL` 仍为 `39.2%`）。
   - **Goal Chain Stage-2 的时间超时权衡**：在 Goal Chain 上，Arm B 明显改善了 Stage-1 执行（`grasped_no_subgoal: 227 → 178`, `s1_reg: 30 → 24`），但长程两阶段切换后的 `step1_only_timeout` 由 D3 `206` 升至 `294`（与 Chain 离线 `MSE10 0.02026 vs 0.01941` 一致），说明 48 帧以内的单阶段因果上下文对单步操作（Combination 特别是 BiB 精密放置）收益显著，但对跨子任务的长时程阶段衔接（Goal Chain Stage-1→Stage-2 切换）仍不足以突破 D3 上限。

---

## 8. 代码与产物索引

- **核心代码**：[__init__.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/__init__.py), [causal_context.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/causal_context.py), [context_matching.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/context_matching.py), [model.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/model.py), [data.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/data.py), [pretrain.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/pretrain.py), [train_policy.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/train_policy.py), [eval_cl.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/eval_cl.py), [eval_diagnostics.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/eval_diagnostics.py), [analyze_and_report.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/analyze_and_report.py)
- **单元测试与 Phase 0**：[test_d81_core.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/tests/test_d81_core.py), [phase0_diag.py](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/phase0_diag.py), [phase0_diag.json](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/phase0/phase0_diag.json), [causal_d42_context_all.npz](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/cache/causal_d42_context_all.npz)
- **预训练、诊断与闭环产物**：`exp_d/d8_1/outputs/{pretrain,diagnostics,policies,eval}/` 与统一汇总 [d81_summary.json](file:///data2/huangxiangyun/project/icl/exp_d/d8_1/outputs/d81_summary.json)

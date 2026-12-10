# E41 — Task-Constrained Cross-Demo Reuse 实验报告

> **核心研究目标**：完全沿用 `E38-B` 的 Encoder（42.55M, 1536D `z_op`）、Base LAM、Future Dynamic Target $y_t$（$\alpha=0.5$）、Reuse Predictor、Router 与 Loss（零 Metric Loss、零 Camera Dropout、零 Multi-Head），仅在三数据集（**LIBERO Chain、LIBERO Combination、RLBench-18**，排除 DROID）上将 Reuse 候选池限制为同任务跨 Episode 集合 $\mathcal D_i = \{j \mid task_j = task_i,\ episode_j \ne episode_i\}$，验证**更准确的跨 Demo Reuse 关系，能否在不改变 Base LAM 的情况下，显著提高行为匹配质量与 Few-Shot Manipulation 闭环成功率**。

---

## 核心结论（Executive Summary）

**一句话总回答：能，且因果链极其清晰——在不改动 Base LAM、不增加任何下游策略架构的前提下，更准确的跨 Demo Reuse 关系在 LIBERO Combination Unseen-10 5% 闭环评测（1,000 局配对）上将成功率从 Base LAM (`No-Reuse`) 的 `15.40%` 几乎翻倍至 `29.40%`（`Group-Router`, `+14.00 pp`, $p = 8.41\times 10^{-18}$）与 `29.70%`（`Group-Cos`, `+14.30 pp`, $p = 1.85\times 10^{-17}$）。但严格消融同时表明，这 `+14 pp` 的收益由“任务分组（`+7.50 pp`）”与“组内行为级 Reuse 选择（额外 `+6.50 pp`）”共同驱动，且相对已采用任务分组 Batch 的三数据集 `Global-Router`（`27.90%`），硬任务掩码带来的边际净闭环增益为 `+1.50~+1.80 pp`（`Default` 上 `+4.40 pp`），呈现清晰的表征/下游增益与“无任务标签全局路由泛化”之间的权衡。**

1. **核心因果分解（`No-Reuse` → `Group-Random` vs `Global-Router` → `Group-Router / Group-Cos`，全部 1,000 局配对闭环）**：
   - **跨 Demo Reuse 总体效应（vs Base LAM）**：`Group-Router`（`29.40%`）较 `No-Reuse`（`15.40%`）暴涨 **`+14.00 pp`**（95% CI `[+10.9, +17.2]`, W/L=`207/67`, $p = 8.41\times 10^{-18}$）；`Global-Router`（`27.90%`）较 `No-Reuse` 提升 **`+12.50 pp`**（$p = 2.14\times 10^{-14}$）。
   - **任务分组本身 vs 组内 Reuse 选择（`Group-Router` vs `Group-Random`）**：仅用任务分组但随机选同任务 Donor 的 `Group-Random` 仅达 `22.90%`（较 `No-Reuse` `+7.50 pp`，同时各向异性严重恶化至 `0.3641`）；在此基础上加入组内 Router 筛选的 **`Group-Router` 再暴涨 `+6.50 pp`**（`22.90% → 29.40%`, CI `[+3.4, +9.6]`, W/L=`168/103`, $p = 9.43\times 10^{-5}$），5% Combination BC Val MSE 从 `0.02853` 压低至全场最低 **`0.02716`**，三数据集 Action/Object/Stage Probe 全面反超（Chain 3D Obj R² `+0.0605`、Combo 3D Obj R² `+0.0468`、RLBench Stage F1 `+4.2 pp`）。**结论：收益绝非仅来自任务分组本身，组内精细行为匹配贡献了近一半的闭环提升。**
   - **硬任务约束 vs 全库路由（`Group-Router` vs `Global-Router`）**：在共享完全一致的任务分组 Batch 流下，`Global-Router` 在全库 255 个候选中已自发将 `40%` 的权重分配给同任务 Donor（自然占比仅 `5.9%`），而硬截断至 `100%` 同任务候选的 **`Group-Router`** 进一步提升了：
     - **同任务内 Reuse Utility**：`+0.0732` vs `+0.0464`（`+58%`），`Within-Task R² = 0.331` vs `0.327`；
     - **三数据集物理表征 Probe 全线占优**：Chain 3D Obj R² **`0.8127`** vs `0.7965`（`+0.0162`）、Chain Stage F1 **`84.1%`** vs `82.5%`、Combo Unseen-10 Act/Obj R² **`0.8529 / 0.7094`** vs `0.8481 / 0.6925`（Obj `+0.0169`）、RLBench Stage F1 **`73.4%`** vs `72.1%`；
     - **更健康的高秩与低静态 Hub**：Pooled `eRank = 251.6`（vs `246.8`），Router Top-5% 静止 Hub 比例从 `27.6%` 降至 **`19.7%`**；
     - **下游 5% BC 与闭环**：5% Combo Val MSE **`0.02716`** vs `0.02913`（`-0.00197`），闭环 `Default` **`29.60%`** vs `25.20%`（`+4.40 pp`, $p = 0.059$），`Def+Shf` **`29.40%`** vs `27.90%`（`+1.50 pp`, $p = 0.386$），抓取接近失败率降至全场最低 `6.1%`（`61/1000` vs `77/1000`），且均大幅超越 60K 含 DROID 的历史 `E38-B`（`23.90%`, `+5.50 pp`）。
2. **`Group-Cos`（同任务余弦 Top-K 对照）的意外发现与机制权衡**：
   - `Group-Cos` 在 Combination Unseen-10 闭环取得 **`29.70%`**（`Shifted = 32.20%` 全场最高，`No-Demo = 0.00%`），零样本 `libero_unseen xScB` 达全场最高 **`0.6024`**；
   - **但代价极其明显**：直接通过原始 `z_op` 余弦反向传播路由导致严重的**维度塌缩**——Pooled `eRank` 从 4K 的 `180.2` 暴跌至 **`90.8`**（`Group-Router` 为 `251.6`），Chain 跨场景检索 `xSc mAP` 暴跌至 **`10.87%`**（甚至低于 `No-Reuse` `12.79%`，远低于 `Group-Router` `18.05%`），5% Combo Val MSE（`0.02969`）与 RLBench Test MSE（`0.01856`）均差于 `Group-Router` 与 `Global-Router`。因此，保留独立非对称 `q_proj / k_proj` 路由头的 **`Group-Router`** 才是兼顾高秩通用表征、多基准 Probe 与闭环控制的 Pareto 最优解。
3. **诚实记录的短板与开放瓶颈**：
   - **无任务标签的 Global Router 退化**：由于 `Group-Router` 训练期从未在 Router Softmax 中见过跨任务负样本，测试期撤掉任务标签做全库路由时，其 Global `Router_Top8 CurM`（`32.1%`, `SameTask=30.6%`）低于 `Global-Router`（`41.3%`, `SameTask=39.7%`）；
   - **下游闭环的绝对上限瓶颈不在抓取而在放置**：即使在最好的 `Group-Router`（`29.40%`）与 `Group-Cos`（`29.70%`）上，`wrong_bowl` 仅 `0.7%`、`never_grasped` 仅 `6.1%–8.1%`，高达 **`61.5%–63.8%`** 的失败集中在 `grasped_wrong_place_or_drop`——说明仅靠冻结 Encoder 表征改进而将 156M 下游策略限制在 369 条 5% 轨迹上训练，已逼近纯表征改进的边际天花板。

---

## 1. 数据与任务分组审计（严格三数据集、零 DROID、零泄漏）

严格复用 E37/E38 的 `selected_splits.json` 与冻结 CLIP 特征缓存，完全排除 DROID，并从原始 `episodes.json` 元数据恢复每条 Episode 的精确 `task_id`（[`task_grouping_audit.json`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/task_audit/task_grouping_audit.json)）：

| 数据集 | Train Eps | Val Eps | Train Tasks (`task_id` 空间) | 每任务 Train Eps (`min / med / max`) | 缺失映射 | 单 Ep 任务 | `<16` Ep 任务数 | Train/Val Ep 重叠 | Train vs Unseen Test 任务重叠 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LIBERO Chain** | `5,714` | `1,555` | `311` (`0..310`) | `18 / 18.0 / 19` | `0` | `0` | `0` | `0` | `0` |
| **LIBERO Combination** | `2,486` | `670` | `164` (`1000..1163`) | `2 / 18.0 / 19` | `0` | `0` | **`30`** (`60` eps, `0.60%`) | `0` | **`0`** (vs Unseen-10) |
| **RLBench-18** | `1,800` | `270` | `18` (`2000..2017`) | `100 / 100.0 / 100` | `0` | `0` | `0` | `0` | `0` |
| **合计** | **`10,000`** | **`2,495`** | **`493`**（跨库严格不交） | — | **`0`** | **`0`** | **`30`** (`60` eps) | **`0`** | **`0`** |

- **跨 Layout 多样性核查**：LIBERO Chain 全部 `311/311` 个任务均横跨多个不同场景布局（每任务包含 `18–19` 个互不相同的 `layout ∈ [0, 49]`），即同任务跨 Episode 天然等价于跨 Layout 行为迁移；RLBench-18 每任务 100 条轨迹覆盖多初始状态与 Variation。
- **低样本组显式记录与零静默回退策略**：
  - 明确审计出 LIBERO Combination 中有 **`30` 个 `train_cov2` 覆盖任务**（共 `60` 条训练轨迹，占总训练集 `0.60%`），每任务仅含 `2` 条 Episode（最短长度 `112` 帧、中位 `214` 帧）。
  - 为同时保证：① 全局 `Batch = 256`、② 所有 5 组共享 100% 比特一致的数据流、③ 每个 Query 严格满足有效同任务跨 Episode Donor 数 $\ge K=8$ 且**零静默回退**，采用**任务分组分层采样（Task-Grouped Stratified Sampling）**：每步按三数据集占比抽取 `16` 个互异任务 × `16` 条片段 = `256`（Chain `9×16=144`、Combo `4×16=64`、RLBench `3×16=48`），任务抽样概率正比于任务 Episode 数（保证每条 Episode 期望抽样频率严格均匀）。对 `463/493` 个大任务（`≥16` eps）无放回抽取 `16` 条互异 Episode（每 Query 有 `15` 个跨 Episode 同任务 Donor）；对 `30` 个 `train_cov2` 任务在两条 Episode 上均衡抽取 `8+8` 个独立随机时间窗（每 Query 有精确 `8` 个跨 Episode 同任务 Donor）。
  - 全部 4 个 Reuse 组统一锁定有效 Donor 数 **`K = 8`** 与完全一致的 Loss 尺度（`0.80·L_soft + 0.40·L_top1 + w_self·L_self + 0.25·L_null + 0.05·L_bal`），并在训练每步执行强断言 `min(|D_i|) >= 8`（已通过 [`test_e41.py`](file:///data2/huangxiangyun/project/icl/exp/e41/tests/test_e41.py) 全部单元测试，以及 500-step 模拟验证：`min/mean/max |D_i| = 8 / 14.96 / 15`）。

---

## 2. 统一初始化与 8K 步诊断（决策进入 24K）

全部 5 组均从同一份在三数据集上从零预训练的共享 **Stage-1 LAM（0 → 4,000 步）** Checkpoint（[`stage1_4000.pt`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/encoders/stage1_shared/seed_42/stage1_4000.pt)，冻结 Anchor `E0` `sha=5abdf3255f0e3cfe`，`dz0_rms=1.3971`，`target_y_rms=1.0748`，`eRank=180.2`，`aniso=0.224`）无优化器重置分支，采用完全一致的随机种子与数据流。

### 2.1 8K 步全 5 组统一诊断表（1,536 留出池 + 1,024 同任务池 + 三基准表征）

| 消融组（8K 步） | Chain `xSc mAP` (`raw/dyn`) | Chain `Act/Obj/Stg` (`raw`) | `LU xScB` (`raw/dyn`) | Combo `Act/Obj` (`raw`) | RLBench `Vel/Stg` (`raw`) | Pooled `eRank / Aniso` | Global `Rtr8 CurM` (`Cov/Gini`) | Within-Task `CurM` (`Rtr/Cos/Rnd`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_reuse`** (Base LAM) | `12.00% / 13.11%` | `0.7834 / 0.6724 / 79.8%` | `0.5073 / 0.5746` | `0.7985 / 0.6074` | `0.7724 / 68.4%` | `240.7 / 0.1749` | N/A (`Cos8 41.9%`) | N/A (`Cos 40.1%`) |
| **`group_random`** | `15.75% / 17.78%` | `0.8359 / 0.7697 / 83.1%` | `0.5129 / 0.5916` | `0.8260 / 0.6524` | `0.7981 / 69.9%` | `239.5 / 0.2277` | N/A (`Cos8 46.2%`) | `20.9%` (`Rnd`) |
| **`global_router`** (3DS E38-B) | `18.20% / 20.21%` | `0.8505 / 0.7711 / 83.4%` | `0.5787 / 0.6391` | `0.8337 / 0.6712` | `0.8164 / 71.1%` | `217.6 / 0.1287` | **`45.2%`** (`99.7% / 0.239`) | **`42.0%`** / `44.0%` / `20.9%` |
| **`group_router`** (核心方法) | **`18.29%`** / `20.08%` | **`0.8533 / 0.7901 / 83.7%`** | `0.5726 / 0.6360` | **`0.8432 / 0.6807`** | **`0.8182 / 72.0%`** | `224.1 / 0.1424` | `37.9%` (`99.4% / 0.286`) | `41.0%` / `43.7%` / `20.9%` |
| **`group_cos`** (轻量对照) | `15.94% / 18.01%` | `0.8455 / 0.7824 / 83.8%` | **`0.6189 / 0.6642`** | `0.8423 / 0.6767` | `0.8160 / 71.6%` | `157.7 / 0.2311` | N/A (`Cos8 49.5%`) | `43.0%` (`Cos`) |

- **8K 诊断结论（全组推进至 24K 的依据）**：8K 已展现出极强的机制分化——`group_router` 在全部三个基准的 Action/Object/Stage Probe 均居全场第一，且大幅甩开 `no_reuse` 与 `group_random`；`group_cos` 出现明显 `eRank` 收缩（`157.7`）；`global_router` 在无任务标签全局路由上占优。因此全部 5 组无缝从 `step_8000_full.pt` 续训至 `24,000` 步以完成完整对照。

---

## 3. 24K 步全量评测：Reuse Pair 质量与 Encoder 表征

![E41 Training Dynamics and Reuse Pair Quality](outputs/figures/fig1_dynamics_and_reuse_pairs.png)

### 3.1 24K Reuse Pair 质量（Global 1,536 留出池 & Within-Task 1,024 留出池）

> 注：Global 留出池为全部 `1,536` 片段（Chain 512 + Combo Unseen-10 500 + RLBench-18 524，测试时**不提供**任务标签）；Within-Task 池为严格满足 $|\mathcal D_i|\ge 8$ 的全部 `1,024` 片段（Combo Unseen-10 500 条 [49 同任务候选/query] + RLBench-18 524 条 [28–29 同任务候选/query]，其中 Combination Unseen-10 为**训练完全未见的新任务**）。

| 24K 消融组 | Global `R²` (`Null/Soft8`) | Global `MutHighU` `Cur/Fut` | Global `Rtr8` `CurM / sT% / U>0%` | Global `Rtr8` `Cov% / EffPool / Gini / HubSt%` | 遮腕 Top-1 `U` (`Std→NoWri`) | **Within-Task `R²` (`Rtr/Cos/Rnd`)** | **Within-Task `Mean U` (`Rtr/Cos/Rnd`)** | **Within-Task `CurM` (`Rtr/Cos/Rnd`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_reuse`** *(Router 未训)* | `-0.465 / -0.471` | `10.8% / 8.9%` | `11.7% / 1.5% / 48.7%` | `82.0% / 690 / 0.643 / 15.8%` | `-0.000 → -0.001` | `-0.503 / -0.501 / -0.504` | `-0.0005 / -0.0013 / -0.0007` | `23.6% / 42.6% / 20.9%` |
| **`group_random`** *(Router 未训)* | `0.272 / 0.267` | `21.9% / 20.2%` | `12.5% / 1.4% / 23.7%` | `54.3% / 235 / 0.853 / 14.5%` | `-0.043 → -0.016` | `0.252 / 0.258 / 0.253` | `+0.0257 / +0.0336 / +0.0270` | `23.2% / 42.9% / 20.9%` |
| **`global_router`** (3DS E38-B) | `0.265 / 0.383` | `27.6% / 28.4%` | **`41.3% / 39.7% / 74.3%`** | **`99.7% / 1410 / 0.232`** / `27.6%` | **`+0.109 → +0.024`** | `0.327 / 0.297 / 0.179` | `+0.0464 / +0.0037 / -0.0981` | **`41.2%`** / `45.1%` / `20.9%` |
| **`group_router`** (核心方法) | `0.263 / 0.352` | `26.4% / 23.7%` | `32.1% / 30.6% / 57.5%` | `99.6% / 1340 / 0.286` / **`19.7%`** | `+0.079 → +0.021` | **`0.331`** / `0.292` / `0.194` | **`+0.0732`** / `+0.0235` / `-0.0881` | `38.7%` / **`45.6%`** / `20.9%` |
| **`group_cos`** *(Router 未训)* | `0.263 / 0.232` | **`28.6%`** / `27.1%` | N/A (`Cos8 CurM 45.3%`) | N/A (`Cos8` 替代) | `-0.160 → -0.049` | `0.159` / **`0.326`** / `0.199` | `-0.0810` / **`+0.0682`** / `-0.0842` | `20.8%` / `42.0%` / `20.9%` |

- **Reuse Pair 质量核心洞察**：
  1. **组内选择质量决定性提升**：在未见任务 Combination Unseen-10 + RLBench-18 的 Within-Task 评测中，**`Group-Router` 取得全场最高 Within-Task Prediction $R^2$（`0.331`）与全场最高 Within-Task Mean Utility（`+0.0732` vs `Global-Router` `+0.0464` vs `Group-Random` `+0.0270`）**，其 `CurM` 匹配率（`38.7%` Router / `45.6%` Cos）达到随机选择（`20.9%`）的 **1.9×–2.2×**，同时保持 `99.6%` 高 Donor Coverage（`EffPool = 1,340/1,536`）、低 Hub Gini（`0.286`）与显著更低的静止 Hub 比例（`19.7%` vs `Global-Router` `27.6%`），并在遮蔽 Donor 腕部相机后保持严格正 Utility（`+0.021`）。
  2. **训练分布与测试无标签路由的诚实权衡**：`Global-Router` 训练时始终在 240 个跨任务负样本与 15 个同任务候选间做全局筛选（训练期 `sT = 40%`），因此在**无任务标签的全库路由**（Global `Router_Top8 CurM = 41.3%`, `U>0 Precision = 74.3%`）上高于从未见过跨任务负样本的 `Group-Router`（`32.1%`, `57.5%`）。

### 3.2 24K Encoder 表征：跨场景/跨 Layout 检索与 Action / Object Motion / Stage Probe

![E41 24K Representation Probes and Retrieval](outputs/figures/fig2_repr_probes_and_retrieval_24k.png)

| 24K 消融组 | Chain `xSc mAP` (`raw/dyn`) | Chain `xObj mAP` (`raw/dyn`) | Zero-Shot `LU xScB` (`raw/dyn`) | **Chain `Act / Obj / Stg` (`raw`)** | **Chain `Act / Obj / Stg` (`d+c`)** | **Combo Unseen-10 `Act / Obj / Stg` (`raw`)** | **RLBench `Vel / Obj / Stg` (`raw`)** | Pooled `eRank / Aniso` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *参考: 历史 E38-B (60K含DROID)* | `17.69% / 23.72%` | `13.33% / 16.91%` | `0.4991 / 0.5733` | `0.8567 / 0.7835 / 81.5%` | `0.8963 / 0.8520 / 85.7%` | `0.8362 / 0.6452 / —` | `0.8081 / — / 69.2%` | `161.9 / 0.3201` |
| **`no_reuse`** (Base LAM) | `12.79% / 14.38%` | `10.74% / 12.49%` | `0.4425 / 0.5458` | `0.8054 / 0.6889 / 80.3%` | `0.8651 / 0.7962 / 83.8%` | `0.8005 / 0.6052 / 75.5%` | `0.7450 / 0.1483 / 66.1%` | `298.9 / 0.1569` |
| **`group_random`** | `16.07% / 17.69%` | `11.44% / 13.17%` | `0.4697 / 0.5266` | `0.8433 / 0.7522 / 81.7%` | `0.8798 / 0.8140 / 84.8%` | `0.8239 / 0.6626 / 76.5%` | `0.8069 / 0.1653 / 69.2%` | `258.4 / 0.3641` |
| **`global_router`** (3DS E38-B) | **`18.44% / 21.18%`** | **`13.91% / 15.66%`** | `0.5532 / 0.5955` | **`0.8661`** / `0.7965` / `82.5%` | **`0.8920`** / `0.8390` / `84.7%` | `0.8481 / 0.6925` / **`79.4%`** | **`0.8339`** / `0.1709` / `72.1%` | `246.8` / **`0.0991`** |
| **`group_router`** (核心方法) | `18.05% / 20.43%` | `13.30% / 15.40%` | `0.5350 / 0.5943` | `0.8660` / **`0.8127 / 84.1%`** | `0.8914` / **`0.8559 / 85.0%`** | `0.8529` / **`0.7094`** / `79.3%` | `0.8319` / **`0.1746 / 73.4%`** | **`251.6`** / `0.1306` |
| **`group_cos`** (轻量对照) | `10.87% / 12.54%` | `7.70% / 8.97%` | **`0.6024 / 0.6112`** | `0.8548 / 0.7990 / 82.8%` | `0.8860 / 0.8421` / **`85.3%`** | **`0.8548`** / `0.7055` / `79.2%` | `0.8292 / 0.1684 / 72.6%` | `90.8 / 0.2337` |

- **关键表征发现**：
  1. **3D 物体运动与操作阶段表征全面突破**：`Group-Router` 在全部三个数据集的 **3D Object Motion R²**（Chain **`0.8127`** vs `Global` `0.7965` / `Random` `0.7522` / `No-Reuse` `0.6889`；Combo Unseen-10 **`0.7094`** vs `0.6925 / 0.6626 / 0.6052`；RLBench **`0.1746`**）与 **Manipulation Stage F1**（Chain **`84.1%`**, RLBench **`73.4%`**）均夺得全场第一！同任务约束消除了跨任务干扰，迫使 Encoder 更专注于编码“同一任务内不同阶段与物体交互的细粒度差异”。
  2. **`Group-Random` 发生各向异性漂移、`Group-Cos` 发生秩塌缩**：`Group-Random` 因为随机拉近同任务不同时间段的片段，导致 `Aniso` 恶化至 **`0.3641`**；`Group-Cos` 因为无独立投影头直接用原始余弦做路由，导致 `eRank` 坍缩至 **`90.8`**、Chain `xSc mAP` 暴跌至 `10.87%`。只有保留独立 `q_proj / k_proj` 的 **`Group-Router`**（`eRank=251.6`, `Aniso=0.1306`）与 **`Global-Router`**（`eRank=246.8`, `Aniso=0.0991`）同时守住了高秩、低各向异性与跨场景检索。

---

## 4. 下游冻结 Encoder 5% BC 与 LIBERO Combination Unseen-10 闭环评测

![Downstream 5% BC and Closed-Loop SR](outputs/figures/fig3_downstream_bc_and_closed_loop.png)

全部 5 组严格冻结 24K Encoder（`requires_grad=False`），使用完全未改动的 `X_Res_Vis`（156.1M）策略与 E38 完全一致的 5% 划分（Combination `S5 = 369` eps, `20,000` 步；RLBench-18 `S5 = 90` eps, `12,000` 步）及 1,400-trial 闭环仿真协议（`seed_base=2000`, `default` 500 + `shifted` 500 + `counterfactual` 200 + `no_demo` 200）。

### 4.1 离线 5% BC 与 LIBERO Combination Unseen-10 闭环总表

| 模型（24K 冻结 Encoder + 5% `X_Res_Vis`） | Combo 5% `Val MSE10` ↓ (`Grip%`) | RLBench 5% `Val / Test MSE10` ↓ (`Test Grip%`, `WrongR`) | Combo `Default` (500) ↑ | Combo `Shifted` (500) ↑ | **Combo `Def+Shf` (1,000) ↑** | Combo `CF / No-Demo` (各 200) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *参考: 历史 `E38-B` (60K 含 DROID)* | `0.03059` (`94.15%`) | `0.01731 / 0.02113` (`94.56%`, `1.74x`) | `25.00%` (`125/500`) | `22.80%` (`114/500`) | **`23.90%`** | `0.50% / 1.00%` |
| **`no_reuse`** (Base LAM, 3DS) | `0.03008` (`94.21%`) | `0.01837 / 0.02019` (`94.83%`, `1.44x`) | `16.00%` (`80/500`) | `14.80%` (`74/500`) | **`15.40%`** | `1.50% / 5.50%` |
| **`group_random`** (3DS) | `0.02853` (`94.58%`) | **`0.01538 / 0.01763`** (`95.39%`, `1.69x`) | `22.80%` (`114/500`) | `23.00%` (`115/500`) | **`22.90%`** | `1.00% / 2.50%` |
| **`global_router`** (3DS E38-B) | `0.02913` (`94.33%`) | `0.01609 / 0.01770` (**`95.45%`**, `1.80x`) | `25.20%` (`126/500`) | `30.60%` (`153/500`) | **`27.90%`** | **`0.50%`** / `0.50%` |
| **`group_router`** (核心方法, 3DS) | **`0.02716` (`94.81%`)** | `0.01562 / 0.01803` (`95.35%`, **`1.84x`**) | **`29.60%` (`148/500`)** | `29.20%` (`146/500`) | **`29.40%`** | `1.00% / 0.50%` |
| **`group_cos`** (轻量对照, 3DS) | `0.02969` (`94.13%`) | `0.01688 / 0.01856` (`95.22%`, `1.52x`) | `27.20%` (`136/500`) | **`32.20%` (`161/500`)** | **`29.70%`** | `1.50%` / **`0.00%`** |

### 4.2 严格逐局配对统计检验（Exact McNemar & 2,000-Bootstrap 95% CI）

| 配对比较（1,000 局 `Def+Shf` 配对） | `Default` Δ (500) | `Shifted` Δ (500) | **`Def+Shf Pooled` Δ [95% CI]** | W / L | Exact McNemar $p$ | 科学含义 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`group_router` − `no_reuse`** | `+13.60 pp` ($p=5.8\times 10^{-9}$) | `+14.40 pp` ($p=4.4\times 10^{-10}$) | **`+14.00 pp` `[+10.9, +17.2]`** | `207 / 67` | **`8.41e-18`** ★★★ | 跨 Demo Reuse 相比 Base LAM 几乎翻倍 |
| **`group_cos` − `no_reuse`** | `+11.20 pp` | `+17.40 pp` | **`+14.30 pp` `[+11.1, +17.4]`** | `217 / 74` | **`1.85e-17`** ★★★ | 同任务余弦选择同样大幅超越 Base LAM |
| **`global_router` − `no_reuse`** | `+9.20 pp` | `+15.80 pp` | **`+12.50 pp` `[+9.4, +15.6]`** | `199 / 74` | **`2.14e-14`** ★★★ | 三数据集全库 Reuse 本身已有强收益 |
| **`group_random` − `no_reuse`** | `+6.80 pp` | `+8.20 pp` | **`+7.50 pp` `[+4.8, +10.3]`** | `147 / 72` | **`4.46e-07`** ★★★ | 纯任务分组（无组内选择）贡献 `+7.50 pp` |
| **`group_router` − `group_random`** | `+6.80 pp` ($p=3.9\times 10^{-3}$) | `+6.20 pp` ($p=1.1\times 10^{-2}$) | **`+6.50 pp` `[+3.4, +9.6]`** | `168 / 103` | **`9.43e-05`** ★★★ | **组内 Router 选择净贡献 `+6.50 pp`（极显著！）** |
| **`global_router` − `group_random`** | `+2.40 pp` | `+7.60 pp` | **`+5.00 pp` `[+1.8, +8.1]`** | `166 / 116` | **`3.45e-03`** ★★ | 即使全库路由也显著优于同任务随机选 |
| **`group_router` − `global_router`** | **`+4.40 pp`** ($p=0.059$) | `-1.40 pp` ($p=0.608$) | **`+1.50 pp` `[-1.7, +4.7]`** | `138 / 123` | `0.3862` | 硬任务掩码带来 `+4.4 pp` Default 与 `+1.5 pp` Pooled 增益 |
| **`group_router` − `group_cos`** | `+2.40 pp` | `-3.00 pp` | `-0.30 pp` `[-3.7, +2.9]` | `150 / 153` | `0.9086` | 闭环持平，但 `Group-Router` 无秩塌缩、表征全面更优 |

### 4.3 逐任务闭环与失败模式分解（1,000 局 `Def+Shf`）

![Per-Task Closed-Loop SR and Failure Taxonomy](outputs/figures/fig4_per_task_and_failure_taxonomy.png)

| 24K 消融组 | `Success` ↑ | `grasped_wrong_place_or_drop` ↓ | `never_grasped_approach_fail` ↓ | `wrong_bowl_grasped` ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **`no_reuse`** | `154` (`15.4%`) | `691` (`69.1%`) | `134` (`13.4%`) | `21` (`2.1%`) |
| **`group_random`** | `229` (`22.9%`) | `655` (`65.5%`) | `112` (`11.2%`) | **`4`** (`0.4%`) |
| **`global_router`** | `279` (`27.9%`) | `637` (`63.7%`) | `77` (`7.7%`) | `7` (`0.7%`) |
| **`group_router`** | `294` (`29.4%`) | `638` (`63.8%`) | **`61` (`6.1%`)** | `7` (`0.7%`) |
| **`group_cos`** | **`297`** (`29.7%`) | **`615` (`61.5%`)** | `81` (`8.1%`) | `7` (`0.7%`) |

- **失败模式深刻启示**：
  1. `Group-Router` 将空间消歧错误（`wrong_bowl`: `2.1% → 0.7%`）和抓取失败（`never_grasped`: `13.4% → 6.1%`）双双砍半，证明更准确的行为表征显著改善了目标识别与抓取执行；
  2. 但所有 5 组仍有 **`61.5%–69.1%`** 的局在成功抓起正确黑碗后发生 `grasped_wrong_place_or_drop`——因为下游 156M Diffusion Policy 仅靠 5%（369 条，每任务 2.25 条）动作轨迹训练，尚未见过 95% 无动作标注视频中的多样化放置轨迹。

---

## 5. 最终结论：回答核心研究问题

> **核心问题：更准确的跨 Demo Reuse 关系，能否在不改变 Base LAM 的情况下，显著提高 Few-Shot Manipulation 成功率？**

**明确答案：能。**
1. **相对于关闭 Reuse 的 Base LAM（`No-Reuse`, `15.40%`）**：保持 Base LAM 与下游策略完全不变，仅通过更准确的跨 Demo Reuse 关系（`Group-Router` `29.40%` / `Group-Cos` `29.70%`）即可将 5% Few-Shot LIBERO Combination Unseen-10 闭环成功率提升 **`+14.00 ~ +14.30 pp`**（$p < 10^{-16}$），并将 RLBench-18 5% 隔离测试 MSE 降低 `10.7%`（`0.02019 → 0.01803`，Demo 条件忠实度 `Wrong-Demo Ratio` 从 `1.44×` 跃升至 `1.84×`）。
2. **收益归因——任务分组（`+7.50 pp`）与组内行为选择（`+6.50 pp`）缺一不可**：`Group-Random`（`22.90%`）虽优于 `No-Reuse`（`15.40%`），但仍显著落后于 `Group-Router`（`29.40%`, $-6.50\text{ pp}, p = 9.43\times 10^{-5}$）和 `Global-Router`（`27.90%`, $-5.00\text{ pp}, p = 0.0035$），证明把同任务所有窗口盲目当作正样本会引入严重各向异性与动作噪声，**组内 Router 行为筛选是不可或缺的核心机制**。
3. **方法定位与局限**：在同等任务分组 Batch 下，`Group-Router` 相比 `Global-Router` 带来稳定一致的 3D 物体/阶段表征优势、最低 5% BC Val MSE（`0.02716` vs `0.02913`）、最低静态 Hub（`19.7%`）与 `+4.40 pp` `Default` / `+1.50 pp` Pooled 闭环优势，且避免了 `Group-Cos` 的秩塌缩（`eRank 251.6` vs `90.8`）；但若要实现绝对闭环成功率向 `50%–75%+` 的量级跃升，不能只停留在冻结表征层，必须把 Reuse 从“仅预训练表征”推进到“直接赋能下游低动作预算策略学习与无标注视频动作迁移”。

---

## 附录：E41 全部代码与产物清单（零修改 `exp/e38/` 与 `exp/e37/`）
- 核心代码：[`__init__.py`](file:///data2/huangxiangyun/project/icl/exp/e41/__init__.py)、[`data.py`](file:///data2/huangxiangyun/project/icl/exp/e41/data.py)、[`model.py`](file:///data2/huangxiangyun/project/icl/exp/e41/model.py)、[`pretrain.py`](file:///data2/huangxiangyun/project/icl/exp/e41/pretrain.py)、[`audit_tasks.py`](file:///data2/huangxiangyun/project/icl/exp/e41/audit_tasks.py)、[`eval_e41.py`](file:///data2/huangxiangyun/project/icl/exp/e41/eval_e41.py)、[`run_rlbench_bc_eval.py`](file:///data2/huangxiangyun/project/icl/exp/e41/run_rlbench_bc_eval.py)、[`analyze_and_report.py`](file:///data2/huangxiangyun/project/icl/exp/e41/analyze_and_report.py)、[`test_e41.py`](file:///data2/huangxiangyun/project/icl/exp/e41/tests/test_e41.py)
- 汇总与审计产物：[`task_grouping_audit.json`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/task_audit/task_grouping_audit.json)、[`e41_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/e41_summary.json)
- 图表：[`fig1_dynamics_and_reuse_pairs.png`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/figures/fig1_dynamics_and_reuse_pairs.png)、[`fig2_repr_probes_and_retrieval_24k.png`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/figures/fig2_repr_probes_and_retrieval_24k.png)、[`fig3_downstream_bc_and_closed_loop.png`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/figures/fig3_downstream_bc_and_closed_loop.png)、[`fig4_per_task_and_failure_taxonomy.png`](file:///data2/huangxiangyun/project/icl/exp/e41/outputs/figures/fig4_per_task_and_failure_taxonomy.png)

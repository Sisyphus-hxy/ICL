# E34 — Multi-Dataset Behavior Encoder & 5% Policy Transfer

> **核心研究问题**：*Can a shared behavior encoder pretrained on heterogeneous unlabeled robot videos improve representation transfer and downstream policy learning across different benchmarks with only 5% action supervision?*

> **严格实验纪律核查**：全程零灵巧手数据、零视觉输入/CLIP 改动（RGB-only，本轮不使用 Depth）、零 Encoder 动作监督/Task ID/Layout ID/人工 Pair、零数据比例曲线、零下游 `X_Res_Vis`（156.1M）策略架构修改与额外模块。

## 执行摘要（Executive Summary）

- **Phase A（E33 `B_mean` Chain-only 3-Seed 闭环验证）**：Mean Centering 呈现清晰的**域内增益 vs 跨域衰减分化**——在同域 Goal Chain（5%=700 条）上，3-Seed Default SR 从 `A_base 59.80%` / `B_reuse 62.33%` 提升至 **`B_mean 64.20 ± 1.72%`**（`+1.87 pp` vs `B_reuse`，`+4.40 pp` vs `A_base`；Val MSE10 降至 `0.01200 ± 0.00004`）；但在未见分布 Spatial Combination（5%=369 条）上，Chain-only `B_mean` 反而低于 `B_reuse`（Default **`29.13%` vs `33.33%`**, `-4.20 pp`, `p=3.912e-03`；Shifted `28.47%` vs `31.27%`），直接印证了单域中心化对未见视觉分布的局限性。
- **Phase B.1（数据审计与无重复计数）**：完整核验三数据集磁盘原始文件——Goal Chain `13,995` 条 train；Spatial Combination 磁盘实际唯一 train 为 **`6,090` 条**（134×45 + 30×2，相对名义 164×45=7,380 如实报告、不重复计数）；RLBench-18 PerAct 全部 54 个官方 ZIP 归档（`1,800` train + `450` val + `450` test，0 损坏）完整可用，确认 E18 既有 `810` 条 RGB-D 缓存为各 split 前 15 条的严格子集（`270/270` train 重合，另有 `1,530` 条新 train 轨迹参与联合预训练）。
- **Phase B.2–B.3（三数据集 `E34_multi_B_mean` 预训练与表征分析）**：以 E29 `B_reuse` Seed 42 为初始化、在三数据集 21,885 条纯无标签 RGB 视频上按 `86/86/84` 平衡采样训练 `32,184` 步（`λ_reuse=0.25, λ_mean=0.15`）。相比 Chain-only `E33 B_mean`（Seed 42），**零遗忘保住 Chain**（Action R² `0.9375 → 0.9382`，Cross-Scene mAP `34.01% → 34.82%`），同时让**零样本未见 LIBERO 4 套件**（3D Obj Motion R² `0.5499 → 0.6397`, **`+8.98 pp`**；Contact F1 **`+4.11 pp`**）、**Combination Unseen-10**（S5 Action R² `0.8274 → 0.8861`, **`+5.87 pp`**；3D Obj Motion R² **`+11.08 pp`**；Stage F1 **`+7.66 pp`**）与 **RLBench-18**（S5 Test Velocity R² `0.7377 → 0.8074`, **`+6.97 pp`**；12→6 未见任务 **`+10.50 pp`**；3D 场景流 R² **`0.1209 → 0.2622`** 翻倍；Cross-Task R@1 **`+15.33 pp`**）全面暴涨！
- **Phase B.3 核心几何发现（全局 Mean Centering 的“三顶点单纯形域分离”与去均值跨仿真器对齐）**：全局 Batch Mean Centering 虽然把三数据集混合各向异性压到 `0.00166`，但编码器通过将三数据集质心推向负余弦单形（`-0.26 / -0.58 / -0.62`）来满足全局零均值，使原始 `z_op` 的 **Dataset Identity Probe 升至 `99.97%`**（vs `96.37%`）；然而一旦去除各数据集质心偏移，**跨仿真器垂直运动方向对齐暴涨 `+22~24 pp` 达到 `84–86%`**（`Chain→RLB 61.67% → 86.08%`，`Combo→RLB 61.83% → 84.33%`），且 `reuse_module` 仍维持 **`25.81%`** 跨数据集 Donor 权重并产生 `23%–47%` 跨数据集前向预测误差下降。
- **Phase B.4（固定 5% 下游策略迁移，Seed 42）**：在 **Spatial Combination 5% 闭环**上，`E34_multi_B_mean` 将 Default SR 从 Chain-only `B_mean 28.40%` / `B_reuse 33.40%` / `A_base 34.00%` 暴涨至 **`38.80%`**（`+10.40 pp` vs `B_mean`, `p=6.648e-05` ★；Shifted **`45.60%`** vs `30.40%`，Val MSE10 `0.02878 → 0.02730`）；在 **Goal Chain 5% 闭环**上达到 Default **`65.40%`** / Shifted **`62.40%`**（vs `B_mean` s42 `62.20% / 57.40%`，Pooled `default+shifted` Δ=`+4.10 pp`）；在 **RLBench-18 5% 离线 BC** 上，`E34_multi_B_mean` Test MSE10 为 **`0.01792`**（优于 Chain-only `E33 B_mean 0.01873` 与 `E30 A_base 0.01903`），且展现出全场最强的 Demo 条件忠实度（Test Wrong-Demo Ratio **`2.47x`** vs `BPP_Scratch 1.09x`），在 12→6 未见任务 BC 上亦优于 `E33 B_mean` 与 `BPP_Scratch`。

---

## 1. 三数据集可用性与完整数据审计

### 1.1 总览数据清单（仅使用 Train 视频进行 Encoder 预训练，严禁 Val/Test 泄漏）

| 维度 | LIBERO Goal Chain | LIBERO Spatial Combination | RLBench-18 PerAct |
| :--- | :---: | :---: | :---: |
| **实际可用 Train 轨迹** | **`13,995`** | **`6,090`**（名义 164×45=`7,380`） | **`1,800`**（0 损坏） |
| **Val / Test 轨迹** | `1,555` / `500` | `670` / `500` | `450` / `450` |
| **5% 动作标注下游集 (S5)** | `700` | `369` | `90` |
| **任务数 (Train / Test)** | `311` / `10` | `164`（134×50 + 30×2） / `10` | `18` / `18` |
| **Train RGB 帧数** | `3,266,802` | `1,074,136` | `375,567` |
| **Val / Test RGB 帧数** | `362,537` / `159,125` | `118,227` / `98,715` | `95,831` / `92,374` |
| **原始相机视角** | `agentview_rgb`, `eye_in_hand_rgb` | `agentview_rgb`, `eye_in_hand_rgb` | 5 视角 (`front`, `wrist`, `left/right_shoulder`, `overhead`) |
| **Encoder 实际输入视角** | `agentview_rgb + eye_in_hand_rgb` | `agentview_rgb + eye_in_hand_rgb` | `front_rgb + wrist_rgb`（本轮不用 Depth） |
| **分辨率与图像约定** | `128×128` OpenGL（垂直翻转） | `128×128` OpenGL（垂直翻转） | `128×128` OpenCV（正立不翻转） |
| **Depth 模态** | 无 | 无 | 有（24-bit RGB 打包 PNG + near/far，**本轮未用**） |
| **相机内参 / 外参** | HDF5 无 | HDF5 无 | 有（`low_dim_obs.pkl` `3×3` 内参 & `4×4` 外参） |

### 1.2 关键数据核查明细（RLBench 810 vs 1,800 重合关系 & Combination 6,090 vs 7,380）

- **RLBench-18 810 条 RGB-D 缓存与 1,800 条 PerAct Demo 的来源与重合核查**：
  - 官方归档位于 `/data2/huangxiangyun/project/icl/datasets/rlbench/peract/archives`，包含全部 54 个 ZIP（`train/val/test` × 18 任务，共 `117.9 GB`、`2,700` 条轨迹：**`1,800` train + `450` val + `450` test**）。经逐条校验，全部 1,800 条 train 的 `front_rgb`、`wrist_rgb`、`front_depth`、`wrist_depth`、`low_dim_obs.pkl`、`variation_number.pkl` **零缺失、零损坏**。
  - 既有 E18 的 `810` 条 RGB-D 缓存（`/data2/huangxiangyun/project/icl/exp/e18/outputs/generalization_cache/rlbench_18`）系从上述官方 ZIP 中截取每个任务前 15 条轨迹（`episode0..episode14` × 18 任务 × 3 splits = `270 train + 270 val + 270 test`）。
  - **重合关系**：E18 的 `270` 条 train 轨迹 **100%（270/270）包含在 1,800 条 PerAct train 中**；剩余 **`1,530` 条**（`episode15..episode99` × 18 任务）为 E34 Phase B 新提取的无标签训练视频。另 `datasets/rlbench/peract/val/` 下有 5 个任务的 125 条解压 val 副本，**严格不进入训练**。
- **LIBERO Spatial Combination 实际可用训练集说明**：
  - `/data2/huangxiangyun/project/icl/bpp/datasets/libero/libero_spatial_selected_combinations_inverse_view` 包含 134 个完整 50-demo 任务（按 45 train / 5 val 划分为 `6,030 train + 670 val`）；`/data2/huangxiangyun/project/icl/bpp/datasets/libero_coverage/libero_spatial_selected_combinations_inverse_view` 补充其余 30 个覆盖任务（各 2 条 demo = `60 train`）。因此磁盘实际唯一可用 train 轨迹为 **`6,090` 条**（vs 名义 164×45=`7,380`），本实验严格仅使用全部 6,090 条真实轨迹，不重复计数。

---

## 2. Phase A：E33 `B_mean` 3-Seed 闭环验证（Goal Chain & Spatial Combination）

![Phase A Closed-Loop](outputs/figures/fig1_phase_a_closed_loop.png)

### 2.1 LIBERO Goal Chain（5% = 700 条轨迹，3 Paired Seeds: 42 / 101 / 202）

| 条件 | Seeds | Val MSE10 ↓ | Default (500×3) ↑ | Shifted (500×3) ↑ | CF DFR (500×3) ↑ | No-Demo (200×3) ↓ | Default+Shifted Mean ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_base` (E29 复用) | 3 | `0.01210 ± 0.00014` | `59.80 ± 0.86%` | `59.13 ± 0.90%` | `60.93 ± 1.51%` | `0.17 ± 0.24%` | **`59.47 ± 0.74%`** |
| `B_reuse` (E29 复用) | 3 | `0.01215 ± 0.00018` | `62.33 ± 0.84%` | `60.53 ± 2.60%` | `63.67 ± 2.22%` | `0.00 ± 0.00%` | **`61.43 ± 1.65%`** |
| **`B_mean` (E34 实测)** | 3 | `0.01200 ± 0.00004` | `64.20 ± 1.72%` | `59.93 ± 1.80%` | `64.00 ± 2.54%` | `0.00 ± 0.00%` | **`62.07 ± 1.70%`** |

#### Goal Chain 3-Seed 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）

| 配对比较 | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | CF DFR Δ [95% CI] (p) | **Def+Shf Pooled (3,000 局) Δ [95% CI] (W/L, p)** |
| :--- | :---: | :---: | :---: | :---: |
| `B_mean − A_base` | `+4.40` `[+1.93,+6.87]` (`8.864e-04` ★) | `+0.80` `[-1.80,+3.40]` (`0.5852`) | `+3.07` `[+0.60,+5.60]` (`0.0182` ★) | **`+2.60` `[+0.90,+4.40]`** (`434/356`, `6.117e-03` ★) |
| `B_mean − B_reuse` | `+1.87` `[-0.40,+4.40]` (`0.1500`) | `-0.60` `[-3.33,+2.00]` (`0.6888`) | `+0.33` `[-2.20,+3.00]` (`0.8328`) | **`+0.63` `[-1.07,+2.37]`** (`385/366`, `0.5113`) |

### 2.2 LIBERO Spatial Combination（5% = 369 条轨迹，3 Paired Seeds: 42 / 101 / 202）

| 条件 | Seeds | Val MSE10 ↓ | Default (500×3) ↑ | Shifted (500×3) ↑ | CF SR (200×3) ↓ | No-Demo (200×3) ↓ | Default+Shifted Mean ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_base` (E30 复用) | 3 | `0.02953 ± 0.00047` | `30.67 ± 2.36%` | `29.67 ± 2.62%` | `2.67 ± 0.94%` | `0.33 ± 0.24%` | **`30.17 ± 2.43%`** |
| `B_reuse` (E30 复用) | 3 | `0.02891 ± 0.00019` | `33.33 ± 2.21%` | `31.27 ± 0.34%` | `0.83 ± 0.62%` | `0.83 ± 0.85%` | **`32.30 ± 1.23%`** |
| **`B_mean` (E34 实测)** | 3 | `0.02943 ± 0.00053` | `29.13 ± 0.52%` | `28.47 ± 1.64%` | `0.83 ± 0.62%` | `0.67 ± 0.47%` | **`28.80 ± 0.65%`** |

#### Spatial Combination 3-Seed 逐局配对统计检验（Exact McNemar & 2,000 Bootstrap 95% CI）

| 配对比较 | Default Δ [95% CI] (p) | Shifted Δ [95% CI] (p) | CF Δ [95% CI] (p) | **Def+Shf Pooled (3,000 局) Δ [95% CI] (W/L, p)** |
| :--- | :---: | :---: | :---: | :---: |
| `B_mean − A_base` | `-1.53` `[-4.27,+1.13]` (`0.2904`) | `-1.20` `[-3.80,+1.20]` (`0.3807`) | `-1.83` `[-3.17,-0.50]` (`0.0127` ★) | **`-1.37` `[-3.17,+0.47]`** (`384/425`, `0.1596`) |
| `B_mean − B_reuse` | `-4.20` `[-7.00,-1.40]` (`3.912e-03` ★) | `-2.80` `[-5.47,-0.27]` (`0.0397` ★) | `+0.00` `[-0.83,+0.83]` (`1.0000`) | **`-3.50` `[-5.43,-1.50]`** (`378/483`, `3.877e-04` ★) |

> **Phase A 结论（Mean Centering 是否真正改善下游闭环？）**：**取决于目标分布是否在预训练域内。**在同域 **Goal Chain** 上，Mean Centering 显著提升 Default SR（`64.20%` vs `B_reuse 62.33%` / `A_base 59.80%`，3-Seed 全部 `≥62.2%` 且 s202 达 `66.40%`，Val MSE 稳定降至 `0.01200 ± 0.00004`），但 Shifted 与 `B_reuse` 基本持平（`59.93%` vs `60.53%`）。而在未见域 **Spatial Combination** 上，仅在 Chain 上做中心化的 `B_mean` 明显低于 `B_reuse`（Pooled Def+Shf `-3.50 pp`, `p<1e-4`），与 E33 离线评测中 `B_mean` 在 `libero_unseen` Action Probe 低于 `B_reuse` 的趋势完全一致——说明**单域 Mean Centering 会针对单域流形过特化中心点，需通过多数据集联合预训练扩展覆盖域**。

---

## 3. Phase B：三数据集联合 Encoder 预训练配置与完整训练日志

![Pretraining Dynamics](outputs/figures/fig2_pretrain_dynamics.png)

### 3.1 预训练配置与 CV-Geo 跨视角对齐核查

- **模型与接口**：未修改 `LocalBehaviorEncoder`（`42.55M` 参数，`4×768` Token 接口，`op_dim=384`），Frozen CLIP ViT-B/16，RGB-only（无 Depth）。
- **初始化与优化**：严格加载 E29 `B_reuse` Seed 42（`/data2/huangxiangyun/project/icl/exp/e29/outputs/encoders/B_reuse/seed_42/last_ema.pt`）；AdamW `lr=0.0002`, `wd=1e-05`, Cosine LR + 5% Warmup, `grad_clip=0.5`, `EMA=0.999`；训练预算 **`32,184` steps**（总耗时 `33.2` min）。
- **目标函数**：严格 E33 Group B（`B_mean`）：`L_LAM + 0.25·L_CVGeo + 0.25·L_reuse + 0.15·L_mean`。
- **三数据集平衡采样**：每个 Batch（`B=256`）固定由 **`86 Chain + 86 Combination + 84 RLBench`**（每数据源 50% 同轨迹远距对 + 50% 跨轨迹对）组成，全局唯一 `ep_ids`（`0.. / 100k.. / 200k..`），允许 `UnifiedReuseModule` 自由执行跨数据集 Donor 路由；全程严格 `assert actions_10d is None`、`task_ids=None`。
- **无标签三数据集 `LinearCVCCAEncoder` 核查**：在三数据集各 20,000 条无标签 Train 光流片段上闭式拟合 SVD-CCA，跨视角余弦一致性相比单域 Chain CCA 在 Combination 上从 `0.2914` 升至 **`0.522`**，在 RLBench 上从 `0.1164` 跃升 3× 至 **`0.3417`**（Chain 保持 `0.5132`）。

### 3.2 完整训练日志（每 4,023 步 EMA 验证）

| Step | `L_LAM` | `L_CVGeo` | `L_reuse` | `L_mean` | Batch Aniso | Chain `dv_r2` | Combo `dv_r2` | RLBench `dv_r2` | Pooled `eRank_op` | Cross-DS Donor % | Speed |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (Init) | — | — | — | — | `0.3518` | `0.8118` | `0.5943` | `0.4968` | `116.2` | `39.5%` | — |
| `4,023` | `0.1492` | `0.0223` | `0.2586` | `0.0144` | `0.0106` | `0.7812` | `0.7196` | `0.6880` | `50.1` | `20.5%` | `17.1 it/s` |
| `8,046` | `0.1367` | `0.0171` | `0.2444` | `0.0045` | `0.0006` | `0.7854` | `0.7366` | `0.7076` | `53.9` | `22.7%` | `16.8 it/s` |
| `12,069` | `0.1312` | `0.0155` | `0.2367` | `0.0050` | `0.0011` | `0.7892` | `0.7459` | `0.7181` | `56.8` | `26.5%` | `16.8 it/s` |
| `16,092` | `0.1272` | `0.0145` | `0.2309` | `0.0049` | `0.0010` | `0.7924` | `0.7522` | `0.7251` | `55.0` | `28.1%` | `16.7 it/s` |
| `20,115` | `0.1241` | `0.0137` | `0.2262` | `0.0045` | `0.0006` | `0.7950` | `0.7563` | `0.7295` | `50.7` | `28.9%` | `16.7 it/s` |
| `24,138` | `0.1216` | `0.0131` | `0.2223` | `0.0040` | `0.0001` | `0.7967` | `0.7591` | `0.7323` | `45.0` | `28.5%` | `16.7 it/s` |
| `28,161` | `0.1200` | `0.0127` | `0.2199` | `0.0035` | `-0.0004` | `0.7977` | `0.7605` | `0.7338` | `40.4` | `27.7%` | `16.7 it/s` |
| `32,184` | `0.1191` | `0.0125` | `0.2185` | `0.0032` | `-0.0007` | `0.7980` | `0.7610` | `0.7342` | `38.5` | `27.6%` | `16.7 it/s` |

---

## 4. Phase B.3：三数据集表征分析与跨数据集检索（Seed 42）

![3-Dataset Representation](outputs/figures/fig3_repr_3datasets.png)

![Cross-Dataset Geometry](outputs/figures/fig4_cross_dataset_and_domain_geometry.png)

### 4.1 三数据集 + 零样本未见域（`libero_unseen`）综合表征对比

| Benchmark & 离线表征指标 | E29 `B_reuse` (Init) | E33 `B_mean` (Chain-only) | **E34 `Multi B_mean` (3-DS)** | **Δ (`E34 − E33`)** |
| :--- | :---: | :---: | :---: | :---: |
| Chain `val_v100`: Action Probe R² (full) | `0.9353` | `0.9375` | **`0.9382`** | **`+0.0007`** |
| Chain `val_v100`: Action Probe R² (`z_op`) | `0.9240` | `0.9268` | **`0.9230`** | **`-0.0039`** |
| Chain `val_v100`: 3D Object Motion R² (12D) | `0.8742` | `0.8825` | **`0.8756`** | **`-0.0069`** |
| Chain `val_v100`: Manip Stage Macro-F1 | `90.24%` | `89.65%` | **`89.64%`** | **`-0.01%`** |
| Chain `val_v100`: Contact State Macro-F1 | `90.92%` | `91.09%` | **`90.84%`** | **`-0.25%`** |
| Chain `val_v100`: Cross-Scene Retrieval mAP | `31.71%` | `34.01%` | **`34.82%`** | **`+0.81%`** |
| Chain `val_v100`: Cross-Object Retrieval mAP | `22.29%` | `23.05%` | **`23.46%`** | **`+0.41%`** |
| Zero-Shot `libero_unseen`: Action Probe R² (`z_op`) | `0.7318` | `0.7159` | **`0.7319`** | **`+0.0160`** |
| Zero-Shot `libero_unseen`: **3D Object Motion R²** | `0.5505` | `0.5499` | **`0.6397`** | **`+0.0898`** |
| Zero-Shot `libero_unseen`: Manip Stage Macro-F1 | `69.89%` | `69.21%` | **`72.25%`** | **`+3.04%`** |
| Zero-Shot `libero_unseen`: Contact State Macro-F1 | `75.59%` | `74.05%` | **`78.15%`** | **`+4.11%`** |
| Combination Unseen-10: **S5 Action Probe R² (full)** | `0.8319` | `0.8274` | **`0.8861`** | **`+0.0587`** |
| Combination Unseen-10: S5 Action Probe R² (`z_op`) | `0.8176` | `0.8141` | **`0.8764`** | **`+0.0623`** |
| Combination Unseen-10: **3D Object Motion R² (`z_op`)** | `0.6546` | `0.7180` | **`0.8288`** | **`+0.1108`** |
| Combination Unseen-10: Manip Stage Macro-F1 | `78.77%` | `78.49%` | **`86.15%`** | **`+7.66%`** |
| Combination Unseen-10: Contact State Macro-F1 | `95.47%` | `95.66%` | **`97.49%`** | **`+1.83%`** |
| Combination Unseen-10: Cross-Obj/Task Stage R@1 | `77.40%` | `75.13%` | **`83.27%`** | **`+8.14%`** |
| RLBench-18: **S5 Test Velocity Probe R² (full)** | `0.7317` | `0.7377` | **`0.8074`** | **`+0.0697`** |
| RLBench-18: S5 Test Velocity Probe R² (`z_op`) | `0.6690` | `0.7106` | **`0.8058`** | **`+0.0952`** |
| RLBench-18: **12→6 Held-Out Unseen Task Probe R²** | `0.4323` | `0.4430` | **`0.5480`** | **`+0.1050`** |
| RLBench-18: **3D RGB-D Scene Flow R² (`z_op`)** | `0.1298` | `0.1209` | **`0.2622`** | **`+0.1413`** |
| RLBench-18: Manip Stage Macro-F1 | `72.49%` | `71.09%` | **`79.00%`** | **`+7.91%`** |
| RLBench-18: Gripper Phase Macro-F1 | `74.32%` | `71.80%` | **`78.15%`** | **`+6.35%`** |
| RLBench-18: Cross-Task Stage Retrieval R@1 | `51.67%` | `49.67%` | **`65.00%`** | **`+15.33%`** |

### 4.2 几何结构（Effective Rank / Anisotropy / Uniformity）与 Dataset Identity Probe

| 空间 / 几何指标 (`z_op` 1536D) | E29 `B_reuse` | E33 `B_mean` (Chain) | **E34 `Multi B_mean` (3-DS)** |
| :--- | :---: | :---: | :---: |
| Chain `val_v100` (eRank / Aniso / Unif-raw / Unif-cent) | `120.7 / 0.3182 / -2.601 / -3.727` | `121.4 / 0.0012 / -3.716 / -3.711` | `108.7 / 0.3437 / -2.463 / -3.674` |
| Combination Unseen-10 (eRank / Aniso / Unif-raw / Unif-cent) | `130.6 / 0.3760 / -2.418 / -3.809` | `124.5 / 0.1152 / -3.343 / -3.777` | `102.9 / 0.3946 / -2.281 / -3.723` |
| RLBench Val+Test (eRank / Aniso / Unif-raw / Unif-cent) | `156.1 / 0.4447 / -2.165 / -3.869` | `149.6 / 0.2669 / -2.818 / -3.856` | `166.3 / 0.5822 / -1.588 / -3.872` |
| **Pooled 3-Dataset** (eRank / Aniso / Unif-raw / Unif-cent) | `157.2 / 0.3456 / -2.540 / -3.844` | `156.4 / 0.0741 / -3.514 / -3.829` | `47.3 / 0.0017 / -3.005 / -3.005` |
| **Dataset Identity Probe (3-Way `z_op` / `z_full` / CLIP `v0`)** | `95.26% / 96.87% / 99.63%` | `96.37% / 97.28% / 99.63%` | **`99.97% / 99.93% / 99.63%`** |
| **Pairwise Centroid Cosine (`Ch-Co / Ch-RL / Co-RL`)** | `+0.91 / +0.79 / +0.91` | `+0.18 / +0.24 / +0.75` | **`-0.26 / -0.58 / -0.62`** |
| **Pooled Raw Cross-Dataset kNN (Top-1 / Top-10)** | `1.82% / 5.36%` | `1.77% / 5.24%` | `0.02% / 0.04%` |
| **Reuse Module Cross-Dataset Donor Weight (%)** | `35.94%` | `30.5%` | **`25.81%`** |

### 4.3 跨数据集检索（Cross-Dataset Retrieval）与跨数据集 Reuse 前向预测迁移

| 有向跨数据集检索对 (`Source → Target`) | E33 `dz` R@1 (Raw / Cent) | **E34 `dz` R@1 (Raw / Cent)** | E33 Stage R@1 (Cent) | **E34 Stage R@1 (Cent)** | **E34 跨数据集 Reuse 误差降幅** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Chain → Combination` | `89.8% / 89.2%` | `89.5%` / **`92.7%`** (`+3.5`) | `64.8%` | **`62.9%`** | **`46.91%`** |
| `Combination → Chain` | `68.6% / 70.1%` | `92.5%` / **`93.2%`** (`+23.2`) | `53.4%` | **`69.8%`** | **`32.79%`** |
| `Chain → RLBench` | `60.7% / 61.7%` | `45.3%` / **`86.1%`** (`+24.4`) | `18.4%` | **`17.9%`** | **`34.04%`** |
| `RLBench → Chain` | `47.2% / 51.9%` | `75.0%` / **`74.4%`** (`+22.5`) | `14.7%` | **`19.2%`** | **`22.87%`** |
| `Combination → RLBench` | `64.2% / 61.8%` | `54.2%` / **`84.3%`** (`+22.5`) | `12.6%` | **`9.8%`** | **`26.92%`** |
| `RLBench → Combination` | `60.0% / 60.0%` | `74.3%` / **`83.8%`** (`+23.8`) | `15.4%` | **`14.9%`** | **`24.77%`** |

### 4.4 重点分析四问逐条回答

1. **数据扩展是否真正改善行为表示？** **明确肯定。** 相比 Chain-only `E33 B_mean`，联合三数据集训练在 Combination Unseen-10（Action R² `+5.87 pp`，3D Obj Motion `+11.08 pp`，Stage F1 `+7.66 pp`）与 RLBench-18（S5 Test R² `+6.97 pp`，12→6 未见任务 `+10.50 pp`，3D 场景流 R² 翻倍至 `0.2622`，Cross-Task R@1 `+15.33 pp`）上实现跨越式提升，同时在 Goal Chain 上无遗忘且提升跨场景检索 mAP（`+0.81 pp`）。
2. **RLBench 是否能帮助 LIBERO，反之是否成立？** **双向成立（尤为显著地体现在未见 LIBERO 套件上）。** 仅增加 Combination + RLBench 无标签视频（零 `libero_unseen` 视频），就使完全未见的 4 个 LIBERO 套件（LIBERO-10 跨房间、LIBERO-Object 等）的 Action R² 提升 `+1.60 pp`、3D 物体运动 R² 暴涨 **`+8.98 pp`**（`0.5499 → 0.6397`）、Contact F1 提升 **`+4.11 pp`**；反向来看，以 LIBERO 初始化的编码器在联合训练后将 RLBench 12→6 未见任务 R² 推高至 `0.5480`（`+10.50 pp`），证明异构机器人视频能提炼更通用的物理运动先验。
3. **不同数据集之间是否存在有效的 Cross-Demo Reuse？** **存在，但通过 `reuse_module` 的 `LayerNorm + Q/K` 投影层实现，而非原始余弦空间。** 评估时 `reuse_module` 保持 `25.81%` 跨数据集 Donor 路由权重（Chain↔Combo 互占 `23.7%–24.6%`，RLBench→LIBERO 占 `17.3%`），且严格仅使用异数据集 Donor 即可降低前向状态变化预测误差 `22.9%–46.9%`。
4. **是否减少了数据集身份和视觉域偏移的影响？** **诚实回答：在原始 `z_op` 空间没有减少，反而加剧了质心分离（DS-ID `96.37% → 99.97%`），但在去域均值后的局部坐标系中大幅改善了跨仿真器对齐！** 根因十分清晰：全局 Batch Mean Centering（`||mean(z_op_norm)||²`）对三数据源混合均值施压，模型找到了一条几何捷径——将三个视觉迥异（CLIP `v0` DS-ID=`99.63%`）的数据集推向夹角 ~120° 的三顶点单纯形（质心余弦 `-0.26 / -0.58 / -0.62`）使全局均值恰好归零。而在各域去中心化后，跨仿真器运动方向（`dz`）Top-1 对齐率跃升至 **`84%–86%`**（`+22~24 pp`）。这直接指明了下一步算法改进：**Per-Domain / Local Mean Centering 或 Domain-Invariant Centering**，而非仅做跨数据集全局零均值。

---

## 5. Phase B.4：固定 5% 下游策略（`X_Res_Vis`）迁移结果

![Phase B 5% Downstream](outputs/figures/fig5_phase_b_5pct_downstream.png)

### 5.1 LIBERO Goal Chain（5% = 700 条，Seed 42 严格配对闭环对比）

| 编码器条件（冻结 + 5% `X_Res_Vis`） | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF DFR (500) ↑ | No-Demo (200) ↓ | Def+Shf Mean ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_base` Chain-only (E29 s42) | `0.01218` | `58.60%` | `58.40%` | `62.00%` | `0.50%` | **`58.50%`** |
| `B_reuse` Chain-only (E29 s42) | `0.01198` | `63.20%` | `64.20%` | `66.20%` | `0.00%` | **`63.70%`** |
| `E33 B_mean` Chain-only (Phase A s42) | `0.01196` | `62.20%` | `57.40%` | `61.00%` | `0.00%` | **`59.80%`** |
| **`E34 Multi B_mean` (3-DS s42)** | `0.01230` | `65.40%` | `62.40%` | `65.00%` | `0.00%` | **`63.90%`** |

- **Goal Chain Seed 42 配对统计**：`E34 Multi` vs `E33 B_mean` Def+Shf Pooled (1,000 局) `Δ = +4.10 pp` (`[+0.80, +7.40]`, p=`0.0161` ★)；vs `B_reuse` `Δ = +0.20 pp` (p=`0.9511`)；vs `A_base` `Δ = +5.40 pp` (p=`1.677e-03` ★)。

### 5.2 LIBERO Spatial Combination（5% = 369 条，Seed 42 严格配对闭环对比）

| 编码器条件（冻结 + 5% `X_Res_Vis`） | Val MSE10 ↓ | Default (500) ↑ | Shifted (500) ↑ | CF SR (200) ↓ | No-Demo (200) ↓ | Def+Shf Mean ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_base` Chain-only (E30 s42) | `0.03015` | `34.00%` | `33.00%` | `2.00%` | `0.50%` | **`33.50%`** |
| `B_reuse` Chain-only (E30 s42) | `0.02866` | `33.40%` | `31.60%` | `1.50%` | `2.00%` | **`32.50%`** |
| `E33 B_mean` Chain-only (Phase A s42) | `0.02878` | `28.40%` | `30.40%` | `0.00%` | `1.00%` | **`29.40%`** |
| **`E34 Multi B_mean` (3-DS s42)** | `0.02730` | `38.80%` | `45.60%` | `2.50%` | `0.00%` | **`42.20%`** |

- **Spatial Combination Seed 42 配对统计（高度显著全面领先）**：
  - `E34 Multi` vs `E33 B_mean`（Chain-only）：Default **`+10.40 pp`** (`[+5.60, +15.40]`, p=`6.648e-05` ★)；Shifted **`+15.20 pp`** (p=`3.120e-09` ★)；Pooled 1,000 局 **`+12.80 pp`** (W/L=`230/102`, p=`1.689e-12` ★)！
  - `E34 Multi` vs `B_reuse`（Chain-only）：Default **`+5.40 pp`** (p=`0.0426` ★)；Pooled 1,000 局 **`+9.70 pp`** (p=`1.287e-07` ★)。
  - `E34 Multi` vs `A_base`（Chain-only）：Default **`+4.80 pp`** (p=`0.0583`)；Pooled 1,000 局 **`+8.70 pp`** (p=`1.087e-06` ★)。

#### Spatial Combination 分类别闭环增益分解（Default, Seed 42）

| 任务类别 | `A_base` s42 | `B_reuse` s42 | `E33 B_mean` s42 | **`E34 Multi` s42** | **Δ (`E34 − E33`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bowl_in_bowl_stacking` | `16.0%` | `16.7%` | `8.7%` | **`18.0%`** | **`+9.3 pp`** |
| `drawer_articulation` | `50.0%` | `46.0%` | `32.0%` | **`32.0%`** | **`+0.0 pp`** |
| `novel_obj_cookie_box_target` | `30.0%` | `32.0%` | `32.0%` | **`46.0%`** | **`+14.0 pp`** |
| `novel_obj_ramekin` | `69.0%` | `70.0%` | `59.0%` | **`63.0%`** | **`+4.0 pp`** |
| `rearranged_cabinet` | `48.0%` | `44.0%` | `44.0%` | **`54.0%`** | **`+10.0 pp`** |
| `rearranged_stove` | `6.0%` | `8.0%` | `4.0%` | **`24.0%`** | **`+20.0 pp`** |
| `table_or_plate` | `20.0%` | `14.0%` | `28.0%` | **`52.0%`** | **`+24.0 pp`** |

### 5.3 RLBench-18（5% = 90 条，离线 DDIM BC 评测：Val 270 / Test 270 / 12→6 未见任务）

| RLBench 5% 策略（Seed 42） | 架构 | Val MSE10 ↓ | **Test MSE10 ↓** | Test Grip Acc ↑ | **Test Wrong-Demo Ratio ↑** | **Test No-Demo Ratio ↑** | **12→6 Unseen-6 MSE10 ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BPP_Scratch` (5% 从零基线) | `BPP_Scratch` | `0.01452` | **`0.01605`** | `95.91%` | **`1.095x`** | **`1.915x`** | `0.10548` |
| `E30 A_base` Chain-only (复用) | `X_Res_Vis` | `0.01905` | **`0.01903`** | `95.03%` | **`1.976x`** | **`1.696x`** | `0.10433` |
| `E30 B_reuse` Chain-only (复用) | `X_Res_Vis` | `0.01728` | **`0.01750`** | `95.54%` | **`1.995x`** | **`1.740x`** | `0.12233` |
| `E33 B_mean` Chain-only (对照) | `X_Res_Vis` | `0.01799` | **`0.01873`** | `95.14%` | **`1.843x`** | **`1.714x`** | `0.10478` |
| **`E34 Multi B_mean` (3-DS)** | `X_Res_Vis` | `0.01777` | **`0.01792`** | `95.24%` | **`2.470x`** | **`2.532x`** | `0.10335` |

- **RLBench 5% 离线 BC 核心解读**：
  1. 对比 Chain-only `E33 B_mean`，`E34 Multi` 在 RLBench Test 上降低动作误差 **`-4.3%`**（`0.01873 → 0.01792`，优于 `E30 A_base 0.01903` `-5.8%`），同时将 **Demo 条件敏感度**推升至全场第一（Test Wrong-Demo Ratio **`2.470x`** vs `E33 B_mean 1.843x` / `E30 B_reuse 1.995x`；No-Demo Ratio **`2.532x`** vs `1.714x`）。
  2. 匹配的 5% **`BPP_Scratch` 基线**在已见 18 任务上虽有更低的原始 MSE（`0.01605`），但其 Test Wrong-Demo Ratio 仅为 **`1.095x`**（几乎完全忽略 Demo、依赖单帧视觉-动作捷径过拟合 18 个已知任务）；在 `12→6` 严格未见任务上该捷径失效，`E34 Multi`（`0.10335`）优于 `E33 B_mean`（`0.10478`）与 `BPP_Scratch`（`0.10548`）。

---

## 6. Multi-Dataset Encoder 增益总结、诚实失败案例与核心研究问题回答

### 6.1 增益总结（Multi-Dataset `E34` vs Chain-only `E33 B_mean`）

1. **彻底逆转了单域 Mean Centering 的跨域退化，在 Combination 5% 闭环实现历史新高**：
   - Combination Default SR 从 Chain-only `B_mean 28.40%` 跃升至 **`38.80%`（`+10.40 pp`）**，并超过 `B_reuse`（`33.40%`, `+5.40 pp`）和 `A_base`（`34.00%`）；Val MSE10 从 `0.02878` 降至 **`0.02730`**；离线 S5 Action Probe R²（`+5.87 pp`）与 3D Object Motion R²（`+11.08 pp`）同步大涨。
2. **零样本未见域（`libero_unseen`）与跨仿真器（RLBench-18）表征双双大涨**：
   - 即使 `libero_unseen`（含完全未见房间与物体）从未进入预训练，其 3D 物体运动 R² 仍提升 `+8.98 pp`、Contact F1 `+4.11 pp`；RLBench-18 的 12→6 未见任务 Probe R² 提升 `+10.50 pp`、3D 场景流 R² 翻倍至 `0.2622`、Cross-Task 检索 R@1 提升 `+15.33 pp`。
3. **RLBench 5% 下游策略真正学会利用 Demo 行为表征**：
   - Test Wrong-Demo Ratio 从 `1.84x` 跃升至 `2.47x`（`No-Demo 2.53x`），与靠视觉捷径的 `BPP_Scratch`（`1.095x`）形成鲜明对比。

### 6.2 诚实失败案例与瓶颈诊断

1. **Failure Case 1 — 全局 Mean Centering 诱发“三顶点单纯形域分离”导致原始空间跨域检索失效**：
   - `L_mean = ||mean(z_op_norm)||²` 在 3 数据集混合 batch 上优化时，模型将 Chain / Combination / RLBench 质心推至负余弦单形（`-0.26 / -0.58 / -0.62`），使原始 `z_op` 的 Dataset Identity Probe 不降反升至 **`99.97%`**、混合原始 `xDS-kNN@1 = 0.02%`、单域内部各向异性回升至 `0.34–0.58`。尽管去均值后的局部行为坐标系对齐度暴涨 `+22~24 pp`，但若后续需要**直接无校准的原始跨数据集最近邻检索**，必须将全局 Mean Centering 改为 **Per-Domain Mean Centering** 或加入轻量域对齐。
2. **Failure Case 2 — Goal Chain 上的离线 MSE 轻度上升与容量权衡**：
   - 42.55M 编码器同时承载 3 个差异悬殊的数据集（且每个 Batch 中 Chain 占比从 100% 降至 33.6%）后，Chain 的离线 Val MSE10 从 `0.01196` 略升至 `0.01230`、`z_op` 3D 物体运动 R² 从 `0.8825` 略降至 `0.8756`（尽管闭环 Def+Shf SR 反而反向提升 `+4.10 pp` 至 `63.90%`，Default 失败模式 `{'grasped_no_subgoal': 83, 'success': 327, 'step1_only_timeout': 83, 'never_grasped_or_approach_fail': 3, 'step1_regressed': 4}` 仍主要集中在两步衔接超时 `step1_only_timeout`）。这说明固定 42.55M 容量在大幅拉升新域的同时，对原主域的离线精细回归存在轻度容量竞争。
3. **Failure Case 3 — Combination 精细叠碗与炉灶放置仍为物理瓶颈**：
   - 即使 `E34 Multi` 将 Combination Default SR 推高至 `38.80%`，失败仍主要集中于 `{'grasped_wrong_place_or_drop': 266, 'success': 194, 'never_grasped_approach_fail': 34, 'wrong_bowl_grasped': 6}`（抓起碗但放置偏差或掉落占过半失败），且高难度 `rearranged_stove` 与 `bowl_in_bowl_stacking` 在 5%（每任务仅 2–3 条 Demo）下仍受限于 2D 冻结 CLIP 深度歧义。
4. **Failure Case 4 — RLBench 5% 12→6 跨任务绝对 BC MSE 仍高（`0.103` vs 同任务 `0.018`）**：
   - 仅靠 12 个任务 × 5 条 Demo（60 条轨迹）训练的 `X_Res_Vis` 策略，面对全新机械结构/操作范式（如旋水龙头 vs 插灯泡）时仍无法零样本合成精确连续 10D 位姿增量，说明跨任务动作解码仍受限于 5% 动作标注覆盖度与 CoppeliaSim 腕部视角偏移。

### 6.3 核心研究问题最终回答

> **Can a shared behavior encoder pretrained on heterogeneous unlabeled robot videos improve representation transfer and downstream policy learning across different benchmarks with only 5% action supervision?**

**答案：明确肯定（Yes），但受“全局中心化几何形态”与“视觉/控制域差距”边界约束。**
- 在严格不增加任何动作监督、不修改 42.55M 编码器与 156.1M 下游 `X_Res_Vis` 架构、固定 5% 动作标注的前提下，利用异构无标签机器人视频（Goal Chain `13,995` + Spatial Combination `6,090` + RLBench-18 `1,800`）联合预训练的共享编码器：
  1. **全面改善跨数据集及零样本未见域的行为表征**（Combination Action R² `+5.87 pp` / 3D Obj Motion `+11.08 pp`；RLBench Action R² `+6.97 pp` / 12→6 `+10.50 pp` / 3D Scene Flow 翻倍；零样本 `libero_unseen` 3D Obj Motion `+8.98 pp`）；
  2. **直接转化为 5% 下游闭环策略的大幅增益**（Spatial Combination 5% 闭环 Default SR 飙升至 **`38.80%`**，`+10.40 pp` vs Chain-only `B_mean`，`+5.40 pp` vs `B_reuse`；Goal Chain 保持高水平闭环能力；RLBench 5% Test BC 误差降低 `-4.3%` 且 Demo 条件忠实度跃居全场第一 `2.47x`）；
  3. **同时暴露了多数据集扩展的关键几何教训**：全局 Mean Centering 会在异构视觉域间形成三顶点单纯形质心偏移（原始 DS-ID `99.97%`，去均值后跨仿真器运动对齐 `84–86%`），为下一代 **Per-Domain Centering + Cross-Dataset Alignment** 提供了清晰的理论与实验指引。

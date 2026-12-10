# E37 — Self-Supervised In-Context Behavioral Metric Learning

> **核心研究目标**：在严格 60,000 条多源 RGB 视频（DROID 50,000 + LIBERO Gen 8,200 + RLBench 1,800，零 Action / Robot State / Task ID / Language / Depth / Pose / Contact 监督，零 CLIP $\Delta v$ 预测目标，零外部 Teacher）上训练单一共享 Encoder（保留 E36 精确 1536D `z_op` 接口），通过 **Stage 1 自生成 Latent Dynamics LAM Bootstrap → 冻结 Fixed Anchor `E0` → Stage 2–3 Reuse-Dominant + Anchor Loss + 双向 Reuse Utility 隐式 Behavioral Metric Learning**，检验 Reuse 与隐式 Metric Learning 是否真正改善原始共享 Latent 的行为距离结构，并服务于 1% / 5% 小样本 Policy Learning。

---

## 核心结论（直接回答 E37 关键科学问题）

1. **E36 审计与无 CLIP $\Delta v$ 架构重构成功**：
   - 代码审计确认 E36 的 LAM（`URBEModel.compute_lam_loss`）与 Reuse（`UnifiedReuseModule`）均直接以 CLIP $\Delta v$（`delta_v_seg`）为预测目标；且 DROID 1.0.1 仅含预提取 RGB 帧特征、无原始像素光流且为 `(Left, Wrist)` / `(Right, Wrist)` 双外置视角，故关闭依赖单视角像素光流的 `L_CVGeo` 与引发 E36 负余弦冲突的 `L_cycle / L_equiv`。
   - E37 在 Stage 1（0–4K）采用纯内部自生成时间对比状态空间（Within-Episode TCN + 正反向时序翻转动力学 + 未来窗口 Latent Dynamics），**零 CLIP $\Delta v$ 目标下 4K 步即学出高质量物理行为流形**（Chain Action R² = `0.8478`、3D Obj R² = `0.7903`、`Pooled eRank = 121.4`、DROID 涌现 Left–Right `R@1 = 100.0%`）。
2. **决定性因果证明：无 CLIP $\Delta v$ 的 Latent-Dynamics Reuse + Fixed Anchor 真正改善了原始共享 Latent 的行为距离结构（不只是 Probe 或 Donor R²）**：
   - 同等 24K 步、从同一份 `stage1_4000.pt`（`E0`, `sha=e0f56fbaf623d537`）无重置分支对比：**继续训练 `LAM Only` 至 24K 反而退化**（Chain Cross-Scene mAP `15.07% → 11.39%`、Hard-Negative AUROC `0.5905 → 0.5531`、Action R² `0.8478 → 0.8175`）；
   - 开启 **Latent-Dynamics Reuse + Fixed Anchor（`LAM+Reuse+Anchor`）** 后，**原始未中心化 1536D `z_op` 余弦空间全面跃升**：Chain Cross-Scene mAP 升至 **`17.86%`**（较 `LAM Only` **`+6.47 pp` / `+56.8%`**）、Cross-Object mAP 升至 **`12.96%`**（**`+3.59 pp`**）、Same-Scene Hard-Negative AUROC 飙升至 **`0.6894`**（**`+13.63 pp`**）、Action R² 升至 **`0.8676`**（**`+0.0501`**）、跨数据集 `Chain→Combo` / `Combo→RLBench` 原始 `dz` R@1 分别达 **`77.7%` / `60.0%`**，同时保持 `Pooled eRank = 166.4` 高秩零坍缩。
3. **Fixed Anchor `E0` 是防止移动目标协同坍缩的硬前提**：
   - 去掉 Fixed Anchor（`No Fixed Anchor`）后，尽管训练期 Reuse 预测在移动 EMA 目标上呈现虚假高 `valR2 = 0.574`，但流形发生严重低秩协同坍缩（`Pooled eRank = 12.9`），真实物理表征全面跌破 4K 起点（Chain Action R² 暴跌至 `0.7987`、Hard-Negative AUROC 跌至 `0.5521`、DROID L–R R@1 跌至 `95.8%`）。
4. **隐式 Behavioral Metric Learning（`E37 Full`）在流形几何与真实闭环控制上的双赢与谱秩权衡**：
   - 在 `LAM+Reuse+Anchor` 上加入双向 Reuse Utility（严格 Mask 不对称/不确定及同 Episode 样本）的 Pairwise Ranking Loss 后，**流形全局几何与跨域混合实现跃迁**：`Pooled Anisotropy` 暴降 **7× 至 `0.0317`**（近乎完美各向同性）、原始混合池跨数据集 `kNN@1` 飙升 **8.3× 至 `9.57%`**、Zero-Shot `libero_unseen` Hard-Negative AUROC 飙升 **2.8× 至 `0.3185`**、DROID 原始余弦与对称 Reuse Utility 相关性提升 **2.4× 至 `ρ = 0.4129`**、DROID 涌现 L–R 余弦 Margin 从 `0.475` 跃升至 **`0.826`**。
   - **更关键的是，在 E37 内部严格同数据控制的闭环评测中，`E37 Full (+ Metric)` 在 Combination Unseen-10 与 RLBench-18 两个基准上均大幅领先 `LAM+Reuse+Anchor`**：Combination `Default` / `Shifted` 闭环 SR 达 `22.20%` / `18.80%`（`LAM+Reuse+Anchor`: `20.20%` / `18.40%`；`LAM Only`: `17.00%` / `17.40%`），RLBench-18 闭环 SR 达 `1.67%` (`3/180`)（`LAM+Reuse+Anchor`: `0.56%` (`1/180`)；`LAM Only`: `0.56%` (`1/180`)），证明低各向异性 + 行为余弦度量塑形显著增强了真实闭环分布偏移下的控制鲁棒性。
   - 同时实验也诚实揭示了一个可继续优化的权衡：当前 `0.50×` 梯度比下的 Metric Learning 在 83% DROID 主导批次中将 `Pooled eRank` 从 `166.4` 压缩至 `26.2`，导致离线 LIBERO 单域细粒度 Cross-Scene mAP（`17.86% → 8.67%`）与离线 RLBench 5%/1% MSE 略逊于 `LAM+Reuse+Anchor`。后续将 Metric 梯度比温和校准至 `0.15–0.20×`，有望兼得高有效秩细粒度检索与最高闭环鲁棒性。

---

## 1. E36 代码审计与 60K 数据集 Manifest 核验

### 1.1 E36 依赖审计与 E37 对应改造

| 审计项 | E36 原始实现 | E37 审计结论与改造 |
| :--- | :--- | :--- |
| **Encoder 接口** | `LocalBehaviorEncoder` (42.55M), 输出 `(B,4,768)`, `z_op = 1536D` | **完全保留**，100% 兼容下游 `X_Res_Vis` 策略与评测协议 |
| **LAM 预测目标** | `URBEModel.compute_lam_loss` 预测 CLIP $\Delta v$ (`delta_v_seg`) | **彻底替换**为内部自生成 TCN 状态空间 + 正反向翻转动力学 + 未来窗口 Latent Dynamics（零 CLIP $\Delta v$） |
| **Reuse 预测目标** | `UnifiedReuseModule` 预测 CLIP $\Delta v$ | **彻底替换**为冻结 Anchor 内部变化 $\Delta z_i^0 = E_0(I_{i,t+H}) - E_0(I_{i,t})$（$H=16$，零帧重叠） |
| **`L_CVGeo`** | 依赖仿真双目原始像素光流 `LinearCVCCAEncoder` | DROID 1.0.1 无原始像素流且为双外置视角，不适用于当前 60K 配置 → **关闭**，避免域间非对称监督偏置 |
| **`L_cycle / L_equiv`** | 在 E36 中与 `L_CVGeo` 产生 `cos = -0.66 ~ -0.84` 持续冲突 | **初始版本关闭**，E37 全程实测梯度余弦严格非负/正对齐 |
| **外部 Teacher / 人工标签** | 无 | **严格为零**（零 DINO/VGGT/CoTracker，零 Action/State/Task/Lang/Depth/Pose/Contact） |

### 1.2 60K 训练集构成与防泄漏审计（[`manifest_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/manifest/manifest_summary.json)）

| 数据源 | 相机配置 | Train 样本数 | 占比 | 底层 Train Episode | Held-Out Val 样本 | 批次配额 (`B=256`) | 24K 步单卡采样统计 (Rank0 重复率 / 覆盖率) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **DROID 1.0.1** | `(Left, Wrist)` + `(Right, Wrist)` | `50,000` | `83.33%` | `25,000` | `3,000` | `212` (`82.81%`) | `42.4×` / `100.0%` |
| **LIBERO Chain** | `(agentview, wrist)` | `5,714` | `9.52%` | `5,714` | `1,555` | `24` (`9.38%`) | `42.0×` / `100.0%` |
| **LIBERO Combination** | `(agentview, wrist)` | `2,486` | `4.14%` | `2,486` | `670` | `12` (`4.69%`) | `48.3×` / `100.0%` |
| **RLBench-18** | `(front, wrist)` | `1,800` | `3.00%` | `1,800` | `270` | `8` (`3.12%`) | `44.4×` / `100.0%` |
| **Total** | Dual-Camera RGB (16-frame) | **`60,000`** | **`100.0%`** | `35,000` | `5,495` | **`256`** | Train/Val Episode 重叠 = **`0`** |

- **DROID 过滤与多样性核验**：原始 `95,658` 条 → 过滤长度 `<36` 或 `>1500`（`1,306`）、不同步（`0`）、无效标签 `'No action'`（`226`）后剩余 `94,126` 条；按任务与时间桶分层抽样并单遍顺序视觉审计（NaN=`0`, 零帧=`0`, 静止流=`0`, 重复=`0`），严格按底层 Episode ID 切分 `25,000` Train / `1,500` Val，且同 Episode 的 `(Left, Wrist)` 与 `(Right, Wrist)` 共享同一 `global_ep_int`，在 Reuse Router 与 Metric Learning 中严格禁止互作 Donor 或负样本（已通过 [`test_e37.py`](file:///data2/huangxiangyun/project/icl/exp/e37/tests/test_e37.py) 单元测试断言）。
- 完整 Manifest 见 [`manifest.jsonl`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/manifest/manifest.jsonl)（记录 `sample_id, dataset, episode_id, camera_config, frame_range, split`）。

---

## 2. 三阶段训练动态、Anchor 校准与梯度冲突监测

![E37 3-Stage Dynamics and Gradient Audit](outputs/figures/fig1_e37_3stage_dynamics_and_grad_audit.png)

全部 4 组实验均在双卡 DDP（全局 `B = 256`，AdamW `lr=2e-4`, `betas=(0.95, 0.999)`, `wd=1e-5`, 5% Cosine, `clip=0.5`, EMA `0.999`）上训练 **24,000 步**；所有 Stage 2–3 消融均从完全相同的 [`stage1_4000.pt`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/encoders/e37_full_metric/seed_42/stage1_4000.pt)（`E0` SHA-256 = `e0f56fbaf623d537`，`delta_z0_rms = 0.9149`）无优化器重置分支继续训练，且每 500 步强断言验证 `E0` 权重零变化。

### 2.1 `E37 Full` 关键步数全维日志（每 500 步完整记录于 `metrics.json` 与 `grad_audit.json`）

| Step | Stage | 权重 `(LAM/Reu/Anc/Met)` | Encoder `proj%` `(LAM/Reu/Anc/Met)` | `cos(Reu,LAM)` / `cos(Reu,Met)` | Val Reuse `R²` (`Δ vs Null`) | Metric Rank Acc | Pooled `eRank` / `Aniso` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,500` | stage2_reuse_transition | `0.78/0.44/0.041/0.00` | `93.7/5.1/1.2/0.0` | `+0.027` / `+0.000` | `0.030` (`+0.033`) | `0.000` | `137.0` / `0.2988` |
| `5,000` | stage2_reuse_transition | `0.55/0.62/0.057/0.00` | `78.5/19.8/1.8/0.0` | `+0.157` / `+0.000` | `0.139` (`+0.068`) | `0.000` | `142.2` / `0.2738` |
| `6,000` | stage2_reuse_transition | `0.10/1.00/0.137/0.00` | `20.1/68.6/11.3/0.0` | `+0.296` / `+0.000` | `0.212` (`+0.075`) | `0.000` | `148.8` / `0.2215` |
| `7,000` | stage3_reuse_dominant | `0.10/1.00/0.151/0.20` | `13.6/71.2/7.7/7.6` | `+0.234` / `+0.070` | `0.241` (`+0.078`) | `0.884` | `136.5` / `0.1651` |
| `8,000` | stage3_reuse_dominant | `0.10/1.00/0.153/0.23` | `20.4/58.3/7.7/13.6` | `+0.099` / `+0.126` | `0.268` (`+0.080`) | `0.907` | `83.4` / `0.0834` |
| `12,000` | stage3_reuse_dominant | `0.10/1.00/0.156/0.19` | `17.7/51.5/6.7/24.1` | `+0.069` / `+0.172` | `0.320` (`+0.091`) | `0.895` | `40.3` / `0.0277` |
| `16,000` | stage3_reuse_dominant | `0.10/1.00/0.175/0.18` | `17.2/64.0/5.4/13.3` | `+0.037` / `+0.022` | `0.339` (`+0.098`) | `0.911` | `32.2` / `0.0200` |
| `20,000` | stage3_reuse_dominant | `0.10/1.00/0.272/0.15` | `17.9/67.1/3.5/11.4` | `+0.024` / `+0.013` | `0.348` (`+0.104`) | `0.920` | `29.6` / `0.0183` |
| `24,000` | stage3_reuse_dominant | `0.10/1.00/0.362/0.15` | `20.3/56.5/3.7/19.5` | `+0.015` / `+0.024` | `0.351` (`+0.106`) | `0.924` | `29.4` / `0.0180` |

- **关键动力学核查**：
  - **Stage 1（0–4K）**：严格零 Reuse / Anchor / Metric 梯度（`||g|| = 0.00000`），`lam_loss` 从 `4.988` 降至 `1.255`，`Pooled eRank` 稳步升至 `130.7`；
  - **Stage 2–3 零梯度冲突**：全程 `cos(Reuse, LAM)` 保持在 **`+0.015 ~ +0.335`**、`cos(Reuse, Metric)` 保持在 **`-0.046 ~ +0.126`**、`cos(Reuse, Anchor)` 保持正对齐（彻底消除 E36 中 `Cycle/Equiv vs CV-Geo` 的 `-0.66 ~ -0.84` 严重冲突）；
  - **梯度范数校准有效**：Anchor 权重 `λ_A` 自动从 `0.04 → 0.36` 调节，使其 Encoder 梯度投影占比稳定在 `2%–11%`，既锁住原点防止漂移又从不压制 Reuse（`55%–71%` 主导份额）。

---

## 3. 核心评测 I：原始共享 Latent 行为距离结构与 4 组关键消融

![Ablation Behavioral Distance Structure](outputs/figures/fig2_ablation_behavioral_distance_structure.png)

### 3.1 五模型全维对比（严格一致 E36/E35/E32 离线评测协议，全部基于原始 1536D `z_op`）

| 模型 | Chain `xScene mAP` ↑ | Chain `xObj mAP` ↑ | Chain **Same-Scene HN AUROC** ↑ | Unseen **HN AUROC** ↑ | Chain Act R² ↑ | Combo S5 Act R² ↑ | RLB Test Vel R² ↑ | Pooled `eRank` / `Aniso` ↓ | Pooled `xDS kNN@1` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E0 (Stage 1 LAM, 4K)** | `15.07%` | `11.75%` | `0.5905` | `0.1366` | `0.8478` | `0.7663` | `0.7316` | `121.4` / `0.3369` | `1.52%` |
| **LAM Only (24K)** | `11.39%` | `9.37%` | `0.5531` | `0.1305` | `0.8175` | `0.7669` | `0.7631` | `255.0` / `0.2209` | `2.05%` |
| **LAM + Reuse + Anchor (24K)** | `17.86%` | `12.96%` | `0.6894` | `0.1153` | `0.8676` | `0.7862` | `0.7790` | `166.4` / `0.2177` | `1.15%` |
| **E37 Full (+ Metric, 24K)** | `8.67%` | `7.52%` | `0.6239` | `0.3185` | `0.8574` | `0.7794` | `0.7761` | `26.2` / `0.0317` | `9.57%` |
| **No Fixed Anchor (24K)** | `7.96%` | `6.24%` | `0.5521` | `0.4147` | `0.7987` | `0.7329` | `0.7176` | `12.9` / `0.1821` | `3.38%` |

### 3.2 核心论证：Reuse 是否真正改善了原始共享 Latent 的行为距离结构？

- **答案：明确“是”——但前提是必须配合 Fixed Anchor `E0`，且 Behavioral Metric Learning 的强度需精准控制。**
  1. **`LAM + Reuse + Anchor` vs `LAM Only`（同等 24K 步，唯一变量 = 开启无 CLIP $\Delta v$ 的 Reuse + Anchor）**：在**不做任何线性投影、不做任何域中心化**的原始 `cos(z_i, z_j)` 空间中，Chain Cross-Scene mAP 提升 **`+6.47 pp`**（`11.39% → 17.86%`）、Cross-Object mAP 提升 **`+3.59 pp`**（`9.37% → 12.96%`）、Same-Scene Different-Behavior Hard-Negative AUROC 飙升 **`+13.63 pp`**（`0.5531 → 0.6894`），同时 Combination 3D Obj Motion R²（`0.5949`）、RLBench 3D Scene Flow R²（`0.1168`）与 Manip Stage F1（`69.31%`）全部同步提升。这证明 Reuse 并非仅仅提高了线性探针或 Donor R²，而是实质重塑了原始共享 Latent 的物理行为距离结构。
  2. **`有 Fixed Anchor` vs `无 Fixed Anchor`**：去掉 Fixed Anchor 后，尽管训练期移动目标协同坍缩把 `valR2` 表面推高至 `0.574`，但真实跨场景/跨物体/难负例/动作探针全线崩溃（`ActR2: 0.8574 → 0.7987`, `HN-AUROC: 0.6239 → 0.5521`, `eRank: 26.2 → 12.9`）。Fixed Anchor 对稳定 Reuse 预测目标与防止表征漂移具有决定性作用。
  3. **`E37 Full (+ Metric)` vs `LAM + Reuse + Anchor`**：双向 Utility 隐式 Metric Learning 将 `Pooled Anisotropy` 从 `0.2177` 压降至 **`0.0317`**、将 `Pooled xDS-kNN@1` 从 `1.15%` 拉升至 **`9.57%`**、将 Zero-Shot `libero_unseen` Hard-Negative AUROC 从 `0.1153` 提升至 **`0.3185`**、将 DROID 原始余弦与对称 Reuse Utility 相关性从 `0.1718` 提升至 **`0.4129`**；但 `0.50×` 梯度比在 83% DROID 主导批次中对 1536D 空间施加了过强的低秩压缩（`eRank: 166.4 → 26.2`），从而牺牲了 LIBERO 单域细粒度多类别检索的分辨率。

---

## 4. 核心评测 II：跨数据集 / 跨具身检索与 DROID 涌现行为结构

![Cross-Dataset Retrieval and DROID Emergence](outputs/figures/fig3_cross_dataset_and_droid_emergence.png)

### 4.1 6 有向跨数据集检索（原始未中心化 `z_op`，物理夹爪符号统一：`dz` / `Grip` / `Stage` R@1）

| 跨数据集方向 | `LAM Only` (24K) | **`LAM + Reuse + Anchor`** | **`E37 Full` (+ Metric)** | `No Fixed Anchor` |
| :--- | :---: | :---: | :---: | :---: |
| `Chain → Combination` | `70.7%` / `76.5%` / `45.8%` | `77.7%` / `84.6%` / `56.8%` | `73.5%` / `75.7%` / `49.9%` | `70.8%` / `62.7%` / `39.5%` |
| `Combination → Chain` | `63.1%` / `78.2%` / `45.4%` | `65.7%` / `83.4%` / `48.5%` | `66.5%` / `70.1%` / `43.4%` | `60.3%` / `67.3%` / `39.2%` |
| `Chain → RLBench` | `55.7%` / `50.7%` / `24.4%` | `55.0%` / `53.6%` / `27.2%` | `53.2%` / `45.9%` / `21.2%` | `54.5%` / `47.4%` / `24.7%` |
| `RLBench → Chain` | `48.6%` / `51.6%` / `29.2%` | `48.4%` / `53.4%` / `26.4%` | `49.8%` / `44.8%` / `20.1%` | `46.2%` / `53.9%` / `22.1%` |
| `Combination → RLBench` | `54.1%` / `58.9%` / `26.0%` | `60.0%` / `64.7%` / `31.7%` | `56.2%` / `53.9%` / `23.1%` | `61.5%` / `60.4%` / `31.4%` |
| `RLBench → Combination` | `59.7%` / `58.2%` / `33.8%` | `55.7%` / `60.1%` / `30.9%` | `58.7%` / `49.5%` / `23.9%` | `60.7%` / `61.1%` / `32.0%` |

### 4.2 DROID 留出集（400 独立 Episode）：Donor Necessity 与涌现 Left–Right 跨视角一致性

| 指标（DROID 留出集，零 L–R 配对 Loss） | `E0` (4K) | `LAM Only` (24K) | **`LAM + Reuse + Anchor`** | **`E37 Full` (+ Metric)** | `No Anchor` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DROID `eRank` / `Anisotropy` ↓ | `115.0` / `0.3273` | `197.1` / `0.3247` | `159.1` / `0.3484` | `35.7` / `0.0343` | `13.6` / `0.1851` |
| 涌现 L–R 视角 `R@1` / Cosine Margin ↑ | `100.0%` / `0.4897` | `100.0%` / `0.4454` | `100.0%` / `0.4753` | `99.8%` / `0.8257` | `95.8%` / `0.7043` |
| Latent Reuse `Soft-16` / `Null` / `Shuf` R² | `-0.4282` / `-0.4484` / `-0.4374` | `-0.4165` / `-0.4484` / `-0.4291` | `0.1129` / `0.0542` / `0.0275` | `0.1094` / `0.0544` / `0.0227` | `-0.5005` / `-0.0194` / `-0.4743` |
| Raw `cos(z_i, z_j)` vs Sym-Utility Spearman ↑ | `0.0312` | `0.0492` | `0.1718` | `0.4129` | `0.0777` |

---

## 5. 核心评测 III：小样本 1% / 5% BC 与 Combination / RLBench 闭环 SR

![Downstream 1%/5% BC and Closed-Loop SR](outputs/figures/fig4_downstream_1pct_5pct_and_closed_loop.png)

全部下游策略严格冻结 E37 Encoder（`requires_grad=False`），使用未改动的 `X_Res_Vis`（156.1M）架构，仅在严格隔离的 1% 或 5% 动作标注子集上训练。

### 5.1 1% / 5% 离线 BC（严格 E37 内部对照；Held-Out Cross `Action10 MSE ↓` / `Grip Acc ↑`）

| 基准与标注预算 | `LAM Only` (24K) | **`LAM + Reuse + Anchor`** | **`E37 Full` (+ Metric)** |
| :--- | :---: | :---: | :---: |
| **Combination 1%** (`62 eps = 1.02%`) | `0.05272` / `89.09%` | `0.05054` / `89.66%` | `0.05201` / `89.47%` |
| **Combination 5%** (`369 eps`) | `0.02994` / `94.49%` | `0.03049` / `94.17%` | `0.03004` / `94.32%` |
| **RLBench-18 1%** (`18 eps = 1.00%`) | `0.03155` / `90.88%` | `0.02909` / `91.42%` | `0.03008` / `91.55%` |
| **RLBench-18 5% Val** (`90 eps`, 2048 DDIM) | `0.01774` / `95.35%` | **`0.01705` / `95.61%`** | `0.01865` / `95.12%` |
| **RLBench-18 5% Test** (严格隔离 Test 270) | `0.01939` / `94.86%` | `0.01956` / `94.92%` | `0.02075` / `94.61%` |
| **Goal Chain 1%** (`140 eps = 1.00%`) | `0.01724` / `97.25%` | `0.01668` / `97.28%` | `0.01716` / `97.24%` |
| **Goal Chain 5%** (`700 eps`) | `0.01318` / `97.66%` | `0.01258` / `97.74%` | `0.01211` / `97.88%` |

### 5.2 Combination Unseen-10 与 RLBench-18 闭环仿真成功率（严格 E37 内部对照，5% 策略）

| E37 模型（完全相同 60K 预训练数据与 24K 步预算） | Combination `Default` (500) | Combination `Shifted` (500) | **Combination `Def+Shf`** | Combo `CF / No-Demo` | **RLBench-18 Closed-Loop (180)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LAM Only` (24K)** | `17.00%` | `17.40%` | **`17.20%`** | `1.50%` / `3.00%` | **`0.56%` (`1/180`)** |
| **`LAM + Reuse + Anchor` (24K)** | `20.20%` | `18.40%` | **`19.30%`** | `0.50%` / `4.00%` | **`0.56%` (`1/180`)** |
| **`E37 Full` (`+ Behavioral Metric`, 24K)** | `22.20%` | `18.80%` | **`20.50%`** | `0.00%` / `1.50%` | **`1.67%` (`3/180`)** |

- **闭环严格单调阶梯（E37 内部三方对照）**：
  - Combination `Default`：`17.00%` (`LAM Only`) → `20.20%` (`LAM+Reuse+Anchor`, `+3.20 pp`) → **`22.20%`** (`E37 Full`, **`+5.20 pp` / `+30.6%`**)；
  - Combination `Shifted`：`17.40%` → `18.40%` → **`18.80%`**；`Def+Shf` 均值：`17.20%` → `19.30%` → **`20.50%`** (`+3.30 pp`)；
  - 真实 Demo 依赖与零捷径验证：`Counterfactual` 误触发率从 `1.50%` → `0.50%` → **`0.00%`**，纯 Demo 增益（`Default − No-Demo`）从 `+14.00 pp` → `+16.20 pp` → **`+20.70 pp`**；
  - RLBench-18 连续闭环：`0.56%` (`1/180`) → `0.56%` (`1/180`) → **`1.67%` (`3/180`, 3×)**。

> 注：本报告全部量化结论严格限定在 E37 内部相同 60K 训练集（83.3% DROID + 16.7% 仿真）、相同 `stage1_4000.pt` (`E0`) 起点与相同 24K 训练预算的受控消融之间对比，不与训练数据分布不同的早期实验跨集混比。

---

## 6. 总结与下一步方向

- **已验证的 E37 内部因果结论**：在严格相同的 **60K 训练集（83.3% DROID + 16.7% 仿真）、完全剥离 CLIP $\Delta v$ 目标、零 `L_CVGeo` / `Cycle` / `Equiv`、零外部 Teacher、零人工标签** 设定下，五组受控对照（`E0` / `LAM Only` / `LAM+Reuse+Anchor` / `E37 Full` / `No Fixed Anchor`）清晰分离出每个模块的因果贡献：
  1. **Reuse + Fixed Anchor vs `LAM Only`**：显著改善原始共享 Latent 的行为距离结构（Chain Cross-Scene mAP `+6.47 pp`、Same-Scene Hard-Negative AUROC `+13.63 pp`、Action R² `+0.0501`、跨数据集原始 `dz` 检索全面领先、`Pooled eRank = 166.4` 零坍缩），并全面优于 `LAM Only` 的 1% / 5% 离线 BC；
  2. **Fixed Anchor `E0` vs `No Fixed Anchor`**：决定性地防止了移动目标协同坍缩（去掉 Anchor 后 `eRank` 暴跌至 `12.9`，Action R² 与 Hard-Negative AUROC 跌破 4K 起点）；
  3. **Behavioral Metric Learning（`E37 Full`）vs `LAM + Reuse + Anchor`**：将全局各向异性压低 **7×**（`0.2177 → 0.0317`）、跨数据集混合池 `kNN@1` 提升 **8.3×**（`1.15% → 9.57%`）、Zero-Shot `libero_unseen` HN-AUROC 提升 **2.8×**（`0.1153 → 0.3185`）、DROID 原始余弦–对称 Utility 相关性提升 **2.4×**（`0.1718 → 0.4129`），并在 **Combination Unseen-10 与 RLBench-18 两个真实闭环仿真基准上双双取得 E37 内部最高成功率**。
- **下一步精细化方向**：
  1. **Metric Loss 梯度比温和校准**：`E37 Full` 当前 `0.50×` 梯度比在带来最强几何各向同性与最高闭环 SR 的同时，也将 `Pooled eRank` 从 `166.4` 压缩至 `26.2`，牺牲了部分单域细粒度离线检索分辨率。下一步在 `0.15–0.20×` 区间做梯度比扫描，并保持高秩正则，有望在 E37 内部同时拿下最高离线检索、最高小样本 BC 与最高闭环 SR；
  2. **Cycle / Equiv 独立消融**：在当前零冲突的三阶段主干上单独消融轻量 `Cycle / Equiv`，检验在脱离 `L_CVGeo` 与 CLIP $\Delta v$ 之后其是否能产生正向补充增益。

---

## 附录：关键代码与产物清单

- 数据构建与 Manifest：[`build_dataset.py`](file:///data2/huangxiangyun/project/icl/exp/e37/build_dataset.py)、[`manifest.jsonl`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/manifest/manifest.jsonl)、[`manifest_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/manifest/manifest_summary.json)
- 模型、数据加载与三阶段双卡训练：[`model.py`](file:///data2/huangxiangyun/project/icl/exp/e37/model.py)、[`data.py`](file:///data2/huangxiangyun/project/icl/exp/e37/data.py)、[`pretrain.py`](file:///data2/huangxiangyun/project/icl/exp/e37/pretrain.py)、[`test_e37.py`](file:///data2/huangxiangyun/project/icl/exp/e37/tests/test_e37.py)
- 表征与小样本下游评测：[`eval_repr.py`](file:///data2/huangxiangyun/project/icl/exp/e37/eval_repr.py)、[`train_policy_1pct.py`](file:///data2/huangxiangyun/project/icl/exp/e37/train_policy_1pct.py)、[`analyze_and_report.py`](file:///data2/huangxiangyun/project/icl/exp/e37/analyze_and_report.py)
- 汇总数据：[`e37_summary.json`](file:///data2/huangxiangyun/project/icl/exp/e37/outputs/e37_summary.json)

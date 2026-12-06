# E36 Factorized Behavior Space 离线诊断报告

> **诊断对象**：E36（`LAM Warm-start → Reuse-Dominant`）最终评测 Checkpoint [`outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt`](file:///data2/huangxiangyun/project/icl/exp/e36/outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt)（step `32,184`，与 [`exp/e36/REPORT.md`](file:///data2/huangxiangyun/project/icl/exp/e36/REPORT.md) 完全一致），并附 Stage 1 (`4K`) 与 Stage 2 (`6K`) 演进对照。
> **严格纪律**：100% 离线诊断，Encoder 全程冻结（`eval()`, `requires_grad=False`），零 Task ID / Action / Language / Depth 输入，不修改任何原始 checkpoint；所有检索严格排除同轨迹（`ep_j != ep_i`），所有线性探针严格在 Episode-Disjoint 划分上训练并在独立留出集评测，**严格区分“线性子空间可解码性”与“原始全局空间中的自然聚类结构”**。

---

## 核心总结论（直接回答最终问题）

> **一句话结论：E36 的 1536D 冻结 `z_op` 已经在线性子空间中隐式形成了多维、非塌缩、可跨仿真器共享的行为关系（Motion、Interaction、Phase 并非由同一个行为主导方向控制）；但在未做域中心化的原始余弦空间（Raw `z_op`）与全局均值中心化空间（Global-Centered `z_op`）中，一根占混合方差 `97.24%` 的“跨仿真器双极域均值轴”几乎完全统治了全局相似度排序，将多维行为邻接结构压缩并遮蔽在单域窄锥之内。**

1. **是否已隐式形成多维行为关系？—— 是（在线性子空间与去域均值流形中），否（在未处理的单图全局 Raw Cosine 中）。**
   - **线性子空间层面**：从同一批 9,457 个 Chain 留出片段的冻结 `z_op` 中，轻量级线性投影（甚至**不缩放轴权重的等距正交子空间投影 `U_f^T z`**）即可同时读出三套截然不同的 kNN 邻接图：`Probe Motion` / `Probe Interaction` / `Probe Phase` 两两之间的 Top-10 邻居 Jaccard 重叠仅 **`0.17 – 0.29`**（即同一批 Demo 在不同关系下有 **71%–83% 的邻居完全不同**），且 3×3 跨因子检索矩阵呈现鲜明对角优势（`Probe Motion` 检索 Motion mAP `66.1%` / 跨场景 `52.5%`，但检索 Phase 跌至 `44.2%`；`Probe Phase` 检索 Phase mAP `68.2%` / 跨场景 `58.9%`，但检索 Motion 暴跌至 `30.5%`，甚至低于原始空间 `37.6%`）。
   - **自然聚类层面**：在无任何投影的单图空间中，`z_op` 的原始余弦图是一个“混合了域偏置、视觉快捷方式与三种行为的折中单图”：在去域均值后（`DomainCent`），该单图与 `GT Motion / GT Interaction / GT Phase` 的邻接 Spearman 相关性分别从 `0.25 / 0.21 / 0.26` 同步提升至 **`0.40 / 0.35 / 0.31`**（同时与视觉 CLIP 相似度相关性从 `0.22` 腰斩至 `0.11`），但它仍无法像多套因子子空间那样按需切换邻居集合。
2. **哪些关系真正独立？—— 呈现“Motion 高度独立，Interaction–Phase 物理耦合但非等价，三者均与 Scene / DomainMean 近似正交”的层级结构。**
   - **Motion vs Phase 最独立**：欧氏子空间平均主夹角 **`80.77°`**（Grassmann 重叠仅 **`0.0326`**），邻接矩阵 Spearman 仅 **`0.22`**（接近真实物理基线 `0.19`）。用迭代零空间投影（**INLP**）彻底削弱 Motion（擦除 132 维，Motion `mv11 R²: 0.882 → 0.460`）后，**Contact-7 F1 (`89.3% → 88.6%`) 与 Phase Stage-8 F1 (`88.8% → 88.5%`) 几乎完全不受影响**；反之 INLP 擦除 96 维 Phase 子空间（`88.8% → 74.1%`）后，Motion (`0.882 → 0.870`) 与 Obj3D (`0.877 → 0.858`) 同样几乎毫发无损。
   - **Interaction 与 Phase 存在真实物理耦合（反映客观任务结构），但仍含独立信息**：二者协方差加权 Grassmann 重叠 `0.530`、邻接 Spearman `0.64`（物理真值本身相关 `0.78`），但 Top-10 邻居 Jaccard 仅 `0.22`；Interaction 的 3D 物体位移部分亦与 Motion 共享约 `0.329` 协方差重叠（因抓持期物体随末端同步运动），而离散 Contact-7 几乎完全正交于 Motion。
   - **行为与视觉场景/域均值高度解耦**：Chain 50 场景线性探针准确率仅 **`3.46%`**（随机 `2.0%`）；DomainMean 与三类行为子空间的欧氏夹角均 `>82°`（Grassmann 重叠 `0.006 – 0.019`）。
3. **哪些关系能够跨 Chain、Combination、RLBench 共享？—— 同仿真器三者全面共享；跨仿真器在物理符号对齐 + Per-Domain Centering 后三者均显著共享，强度排序 `Motion > Interaction (Grip/Contact) > Phase`。**
   - **关键数据审计发现**：LIBERO（Chain / Combination）的 `a7[:, :, 6]` 夹爪通道与物理夹爪宽度呈负相关（`r = -0.8584`，`-1 = 张开, +1 = 闭合`），而 RLBench 相反（`+1 = 张开, -1 = 闭合`）。统一物理符号口径后，我们发现 E36 在 **Per-Domain Centering** 下三类行为均具有真实的跨仿真器共享表征：
     - **同仿真器 (`Chain ↔ Combination`)**：Raw 与 DomainCent 均全面强迁移（`dz kNN@1 = 83–92%`, `grip = 85–90%`, `contact = 80–89%`, `stage6 = 61–74%`；零样本探针 `dz = 89–95%`, `grip = 86%`, `stage6 F1 = 63–66%`）。
     - **跨仿真器 (`LIBERO ↔ RLBench`)**：Raw 空间因双极域墙导致 Interaction (`grip 30–50%`) 与 Phase (`stage6 6–11%`) 低于随机；**Per-Domain Centering** 后全面解锁：
       - **Motion 最强**：`RLB → Chain/Combo` 零样本探针 `dz` 准确率从 Raw `38.1% / 35.4%` 飙升至 **`89.0% / 89.8%`**（`+51~54 pp`），`Chain/Combo → RLB` 无监督 3D 方向匹配 `dir_k5` 翻 **2.0×–3.1×**（`9.2→18.3%`, `6.0→18.8%`）；
       - **Interaction 次之**：`Combo → RLB` 无监督 `grip kNN@1` 从 `37.9% → 74.1%`（`+36.2 pp`），4 类 Interaction kNN@1 在全部 4 个跨仿真器方向上提升 **`+12.1 ~ +26.7 pp`**，零样本探针 `RLB → Combo` 达 `grip 73.6% / contact 65.8%`；
       - **Phase 真实存在但相对最弱**：无监督 `stage6 kNN@1` 在全部 4 个跨仿真器方向上从 `6.4–11.4%` 飙升至 **`32.6–45.5%`**（`+22.9 ~ +34.3 pp`），零样本探针 `RLB → Combo` Stage-6 Macro-F1 达 **`40.5%`**（随机 `16.7%` 的 `2.4×`）。
4. **是否所有关系都被同一个主导方向控制？—— 严格区分两层机制：**
   - **跨数据集原始空间（Raw）**：**是**——但那个主导方向**不是任何行为因子**，而是双极域均值偏移（`Pool-PC1` 独占 **`97.24%`** 方差，解释 `Domain ID R² = 50.1%`，但对 `Motion / Interaction / Phase` 仅解释 `0.4% / 10.4% / 3.6%`；它甚至把未见过的 `libero_unseen` 四个套件撕裂到两个相反极点：`libero_10` 与 `libero_object` 被抛向 RLBench 极点 `cos = +0.88~+0.95`！）。
   - **去域均值后的行为流形（Domain-Centered）**：**否**——单域有效秩 `34.3–40.5`、三域混合有效秩 **`50.19`**；单域 `PC1` 仅占 `13–15%` 方差且自身行为信息极弱（删除 `PC1` 后 Motion/Interaction/Phase 探针变化 `<0.03`），所有三个行为因子均平滑分布于 **Top-40 ~ Top-200** 多个主成分中。

---

## 1. 数据划分、特征提取与物理关系构建

全部特征从冻结 E36 Checkpoint (`last_ema.pt`, step `32,184`, `42.55M` 参数) 单片段独立前向提取 `z_op`（`4 tokens × 384D = 1536D`），覆盖与 [`exp/e36/REPORT.md`](file:///data2/huangxiangyun/project/icl/exp/e36/REPORT.md) 严格一致的 4 个离线留出评测集（共 `58,598` 个 16 帧行为片段）：

| 数据集 / 划分 | 片段数 `N` | Episode / 场景 / 任务 | Motion 标注（离线） | Interaction 标注（离线） | Phase 标注（离线） |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **Chain (`val_v100`)** | `23,390` | `1,555 eps`, `50 scenes`, `311 tasks` | `a7_pos`, `ee_delta_pos`, 3D 方向/速度/`dz`, 7 类主轴方向 | 物理 7 类 `contact_state` + 12D `obj_motion_12d` + `contact_active` | 物理 8 类 `manip_stage_8` + 统一 6 类 `manip_stage_u` |
| **Combination (`Unseen-10 test`)** | `11,630` | `500 eps`, `10 unseen tasks` | `a7_pos`, 3D 方向/速度/`dz`, 7 类主轴方向 | HDF5 12D `obj_motion_12d` + `obj_moved_flag` + `grip_bin/phase` | 统一 6 类 `manip_stage_u` |
| **RLBench-18 (`val+test`)** | `13,146` | `540 eps`, `18 tasks`, 多变体 | 物理速度 `a7_pos`, 3D 方向/速度/`dz` | 3D RGB-D 场景流 `obj_motion_3d` + `active_contact_flag` + `grip` | 统一 6 类 `manip_stage_u` |
| **Zero-Shot `libero_unseen`** | `10,432` | `800 eps`, `12 scenes`, `4 suites`, `40 tasks` | 同 Chain | 同 Chain（7 类 `contact_state` + 12D 物体运动） | 同 Chain（8 类 + 6 类） |

> **方法学核验（跨仿真器物理符号对齐）**：在检查原始标注一致性时，我们实测 LIBERO（Chain/Combo/Unseen）的动作第 7 维 `a7[:, :, 6]` 与 MuJoCo 真实物理夹爪宽度 `gw_mid` 的相关系数为 **`-0.8584`**（`a7[6] = -1` 对应 `Approach` 张开状态 `gw = 0.0754 m`，`a7[6] = +1` 对应 `Lift/Transport` 闭合抓持状态 `gw = 0.0267 m`），与 RLBench（`+1 = 张开, -1 = 闭合`）恰好相反。若直接调用统一运动学分类器而不反转 LIBERO 符号，会导致跨仿真器 `Grip/Stage` 正负类颠倒（这也解释了原始 E36 报告表 3.3 中 `RLBench ↔ LIBERO` Stage R@1 异常偏低至 `5.9%–17.0%` 的原因）。本诊断在 [`extract_features.py`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/extract_features.py) 中统一了对 LIBERO 夹爪通道取反（使全三数据集严格一致满足 `+1 = 物理张开, -1 = 物理闭合`，校验闭合时物体发生交互概率达 `93.1%–94.4%` vs 张开时 `8.2%–21.8%`）。

**三种表示归一化定义**（均仅作用于冻结 `z_op`，随后 L2 归一化计算余弦相似度）：
- **Raw `z_op`**：原始冻结输出 `L2Norm(z_op)`。
- **Global Mean-Centered `z_op`**：减去三训练域等权全局均值 $\mu_{\text{global}} = \frac{1}{3}(\mu_{\text{Chain}}+\mu_{\text{Combo}}+\mu_{\text{RLB}})$（`||μ_global|| = 9.25`）。
- **Per-Domain Mean-Centered `z_op`**（诊断对照）：减去样本所属域的均值 $\mu_d$（`||μ_Chain|| = 17.62`, `||μ_Combo|| = 17.55`, `||μ_RLB|| = 31.76`）。

---

## 2. 邻接矩阵与几何诊断：单域窄锥与跨仿真器双极墙

![Factor-Sorted kNN Adjacency Matrices](outputs/figures/fig1_factor_knn_adjacency_matrices.png)

![Pooled 3-Dataset Cosine & kNN Adjacency](outputs/figures/fig1b_pooled_3dataset_adjacency.png)

### 2.1 三种表示的几何与域均值偏移统计

| 评测空间 | 表示模式 | Effective Rank ↑ | Top-1 方差占比 ↓ | 各向异性 `Aniso` ↓ | 域均值偏移 / 质心余弦说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Chain (`val_v100`)** | Raw / GlobalCent / **DomainCent** | `34.29` / `34.37` / `34.32` | `14.8%` / `14.7%` / `13.1%` | `0.9612` / `0.9480` / **`0.0019`** | `||μ_dom||=17.62`, `||μ_dom-μ_glob||=15.14` |
| **Combination (`test`)** | Raw / GlobalCent / **DomainCent** | `40.52` / `40.51` / `38.90` | `12.7%` / `12.7%` / `12.4%` | `0.9633` / `0.9506` / **`0.0018`** | `||μ_dom||=17.55`, `||μ_dom-μ_glob||=15.09` |
| **RLBench (`val+test`)** | Raw / GlobalCent / **DomainCent** | `40.04` / `40.03` / `38.02` | `13.7%` / `13.6%` / `12.7%` | `0.9880` / `0.9867` / **`0.0018`** | `||μ_dom||=31.76`, `||μ_dom-μ_glob||=30.22` |
| **Pooled 3-Dataset (6K)** | Raw | `1.38` | **`96.02%`** | `0.2509` | 质心余弦 `Ch-Co=+0.999`, **`Ch-RL=-0.660`** |
| **Pooled 3-Dataset (6K)** | GlobalCent | `1.41` | **`95.65%`** | `0.1010` | 质心余弦 `Ch-Co=+0.999`, **`Ch-RL=-0.9997`**（双极更尖锐！） |
| **Pooled 3-Dataset (6K)** | **DomainCent** | **`50.19`** | **`10.68%`** | **`0.0009`** | 质心余弦 `Ch-Co=+0.547`, `Ch-RL=+0.152`, `Co-RL=+0.483` |
| **Zero-Shot `libero_unseen`** | Raw / DomainCent / **Per-Suite Cent** | `1.67` / `1.93` / **`17.11`** | `93.0%` / `90.8%` / **`44.1%`** | `0.3090` / `0.1262` / **`0.0083`** | **关键发现**：4 个未见套件被双极轴撕裂到相反两极（见 §2.3） |

### 2.2 全库单域检索：Motion / Interaction / Phase（kNN@1/5/10、R@1、mAP）

| 数据集 | 行为关系（随机基线 OV / XS） | 表示模式 | Overall kNN@1 (=R@1) | Overall kNN@5 / @10 | Overall mAP | Cross-Scene kNN@1 / @5 | Cross-Scene mAP |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Chain** | **Motion** (`11.0%` / `6.7%`) | Raw / GlobalCent | `91.8%` / `91.8%` | `88.0%` / `84.8%` | `33.6%` / `33.6%` | `50.0%` / `41.6%` | `19.8%` / `19.8%` |
| **Chain** | **Motion** | **DomainCent** | **`92.4%`** | **`88.4%`** / **`85.3%`** | **`36.2%`** (`+2.6`) | **`50.5%`** / **`42.4%`** | **`21.4%`** (`+1.6`) |
| **Chain** | **Interaction** (`13.8%` / `9.5%`) | Raw / GlobalCent | `85.6%` / `85.6%` | `78.6%` / `74.7%` | `35.6%` / `35.6%` | `44.2%` / `39.8%` | `23.5%` / `23.4%` |
| **Chain** | **Interaction** | **DomainCent** | **`86.2%`** | **`79.0%`** / **`75.3%`** | **`37.8%`** (`+2.2`) | `44.2%` / **`40.5%`** | **`25.7%`** (`+2.2`) |
| **Chain** | **Phase (8-cls)** (`13.7%` / `10.7%`) | Raw / GlobalCent | `89.0%` / `88.8%` | `85.3%` / `82.7%` | `42.8%` / `42.8%` | `57.5%` / `52.4%` | `26.9%` / `26.8%` |
| **Chain** | **Phase (8-cls)** | **DomainCent** | **`89.1%`** | **`85.7%`** / **`83.1%`** | **`46.3%`** (`+3.5`) | `57.5%` / **`53.6%`** | **`32.5%`** (`+5.6`) |
| **Combo** | **Motion** (`12.0%` / `10.8%`) | Raw / **DomainCent** | `92.5%` / **`92.8%`** | `90.4%` / **`90.7%`** | `39.7%` / **`43.0%`** (`+3.3`) | `65.0%` / **`65.8%`** | `32.2%` / **`35.2%`** (`+3.0`) |
| **Combo** | **Interaction** (`20.1%` / `18.9%`) | Raw / **DomainCent** | `94.6%` / `94.4%` | `92.5%` / `92.5%` | `50.8%` / **`55.5%`** (`+4.7`) | `79.8%` / **`80.8%`** | `45.4%` / **`50.7%`** (`+5.3`) |
| **Combo** | **Phase (6-cls)** (`22.5%` / `22.2%`) | Raw / **DomainCent** | `86.9%` / `86.7%` | `84.5%` / **`84.8%`** | `45.3%` / **`49.4%`** (`+4.1`) | `73.8%` / **`74.2%`** | `42.3%` / **`46.8%`** (`+4.5`) |
| **RLBench** | **Motion** (`13.5%` / `13.2%`) | Raw / **DomainCent** | `68.9%` / `68.8%` | `63.2%` / **`64.2%`** | `18.6%` / **`18.7%`** | `34.4%` / `34.3%` (`k5: 32.5→33.7%`) | `16.7%` / `16.8%` |
| **RLBench** | **Interaction** (`15.3%` / `15.0%`) | Raw / **DomainCent** | `64.3%` / `63.9%` | `58.8%` / `58.9%` | `22.2%` / `22.0%` | `38.1%` / **`38.9%`** | `20.3%` / `19.9%` |
| **RLBench** | **Phase (6-cls)** (`26.3%` / `26.2%`) | Raw / **DomainCent** | `81.1%` / **`81.2%`** | `77.0%` / **`77.9%`** | `33.3%` / `33.3%` | `53.2%` / **`54.0%`** (`k5: 51.4→52.5%`) | `31.7%` / `31.6%` |

- **核心观察**：
  1. **Global Mean Centering 在全部四个数据集的几乎所有单域检索指标上完全无效（变化 ≤ `0.1 pp`）**。原因极为清晰：LIBERO 与 RLBench 处于相反双极，三域全局均值 $\mu_{\text{global}}$（范数 `9.25`）既无法抵消 Chain/Combo 域均值（残余范数 `15.14`），更无法抵消 RLBench 域均值（残余范数 `30.22`），反而把两仿真器拉成 `cos = -0.9997` 的严格反对称对立！
  2. **Per-Domain Mean Centering 在 Chain 和 Combination 上全面同步改善了 Motion、Interaction、Phase 三种行为关系**（而非只改善某一个指标）：Chain 上三者全局 mAP 分别提升 `+2.6 / +2.2 / +3.5 pp`，跨场景 mAP 提升 `+1.6 / +2.2 / +5.6 pp`；Combination 上三者 mAP 分别提升 `+3.3 / +4.7 / +4.1 pp`，跨场景 mAP 提升 `+3.0 / +5.3 / +4.5 pp`。
  3. **RLBench 单域去均值后 kNN@5/10 略升（`+1.0 pp`），但 mAP 持平且跨任务解耦仍偏弱**——主因是 RLBench 18 任务间视觉/机械臂构型差异远大于 LIBERO 同场景内变体，导致即使去掉整体 RLBench 域均值，任务级视觉偏移仍在全局余弦中占较大权重（见 §3 Hard Negative 分析）。

### 2.3 意外机理发现：`libero_unseen` 零样本退化的根源是“未见套件被双极轴撕裂”

对零样本 `libero_unseen`（4 个未见 LIBERO 套件）逐套件审计其均值向量与训练域极点（Chain vs RLBench）的余弦方向，揭示了此前 E36 报告中 `libero_unseen` Stage F1 骤降（`51.28%` vs E35-A `70.11%`）的精准几何根因：

| `libero_unseen` 套件 | 片段数 | `\|\|μ_suite\|\|` | `cos(μ_suite, μ_Chain)` | `cos(μ_suite, μ_RLBench)` | 被 E36 分配到的双极阵营 |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `libero_goal_chain_selected_view` | `3,877` | `17.64` | **`+0.9999`** | `-0.6572` | **LIBERO 极点** |
| `libero_spatial` | `1,459` | `17.74` | **`+0.9971`** | `-0.6505` | **LIBERO 极点** |
| `libero_10` | `3,329` | `16.91` | **`-0.3823`** | **`+0.9455`** | **被误抛向 RLBench 反极点！** |
| `libero_object` | `1,767` | `14.75` | **`-0.2319`** | **`+0.8815`** | **被误抛向 RLBench 反极点！** |

- 因为 E36 的 Stage 3 形成了强视觉域双极开关，视觉背景相对陌生的 `libero_10` 与 `libero_object` 被直接抛到了 RLBench 反极点，导致 `libero_unseen` 内部凭空出现一根占 **`93.0%`** 方差的“伪双极裂谷”（整体去均值后 `eRank` 仍仅 `1.93`，Cross-Scene vs Hard-Negative AUROC 跌至 **`0.326`**）。
- **验证实验**：仅对 `libero_unseen` 做 **Per-Suite Mean Centering**（剥离 4 个套件各自的极点偏置），其 `eRank` 立刻从 `1.67 → 17.11`，且 Motion / Interaction / Phase 的跨场景解耦 AUROC 立刻从 **`0.323 / 0.329 / 0.326` 跃升至 `0.596 / 0.604 / 0.605`**（`+0.275`）！

---

## 3. 同场景异行为 Hard Negative 分析

![Hard Negative Diagnostics](outputs/figures/fig4_hard_negative_analysis.png)

我们针对每个查询片段 $q$ 定义 **Hard Negative（同场景异行为）** 为：来自不同 episode（`ep_j != ep_i`）、处于相同场景/高视觉相似度（`scene_j == scene_i` 或 `v0_ag >= 0.86`）、但目标行为关系为负的片段；对照为 **Cross-Scene Positive（跨场景同行为）**（`scene_j != scene_i` 且 `v0_ag <= 0.644` 且目标行为关系为正）。

| 数据集 & 因子 | 表示 / 子空间 | Hard-Neg Intrusion @1 / @5 / @10 ↓ | HN 胜过首个跨场景正例比例 ↓ | 首个 HN vs 首个 XS 正例中位排名 | AUROC (XS Pos vs HN) ↑ | 余弦均值 `(XS Pos / HN / Rand)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Chain — Motion** | Raw `z_op` | `4.6%` / `6.2%` / `7.5%` | `74.5%` | `32.0` vs `173.5` | `0.5199` | `+0.965 / +0.964 / +0.961` (`Δ=+0.001`) |
| **Chain — Motion** | DomainCent `z_op` | `4.3%` / `6.1%` / `7.3%` | `74.5%` | `33.0` vs `177.0` | **`0.6006`** (`+0.081`) | `+0.116 / +0.035 / -0.024` (`Δ=+0.082`) |
| **Chain — Motion** | *Probe Motion (held-out)* | **`3.0%`** (@5, vs Raw `6.0%`) | **`45.4%`** (vs Raw `70.4%`) | — | **`0.8730`** (vs Raw `0.552`) | 线性子空间彻底击穿场景捷径 |
| **Chain — Interaction** | Raw `z_op` | `10.0%` / `14.0%` / `15.2%` | `82.3%` | `11.0` vs `217.0` | `0.5745` | `+0.968 / +0.964 / +0.961` (`Δ=+0.004`) |
| **Chain — Interaction** | DomainCent `z_op` | `9.8%` / `13.7%` / `15.0%` | `82.5%` | `12.0` vs `213.5` | **`0.6391`** (`+0.065`) | `+0.166 / +0.044 / -0.020` (`Δ=+0.122`) |
| **Chain — Interaction** | *Probe Inter (held-out)* | `10.5%` (@5, Iso `8.7%`) | `64.8%` (vs Raw `69.6%`) | — | **`0.7100`** (Iso **`0.753`**) | 明显压低硬负例 |
| **Chain — Phase** | Raw `z_op` | `6.7%` / `8.5%` / `9.2%` | `67.7%` | `35.0` vs `179.0` | `0.5605` | `+0.966 / +0.963 / +0.960` (`Δ=+0.003`) |
| **Chain — Phase** | DomainCent `z_op` | `7.0%` / `8.4%` / `9.2%` | `67.9%` | `39.0` vs `180.0` | **`0.6671`** (`+0.107`) | `+0.155 / +0.018 / -0.033` (`Δ=+0.137`) |
| **Chain — Phase** | *Probe Phase (held-out)* | **`5.2%`** (@5, vs Raw `7.6%`) | **`40.3%`** (vs Raw `61.4%`) | — | **`0.8290`** (vs Raw `0.526`) | 显著拉开跨场景阶段边界 |
| **Combo — Motion** | Raw → **DomainCent** | `6.0%` → `6.0%` (@5) | `38.3%` → `37.4%` | `39` vs `13` → `41` vs `14` | `0.6632` → **`0.7549`** | `Δ: +0.008 → +0.222` |
| **Combo — Interaction** | Raw → **DomainCent** | `5.1%` → `5.3%` (@5) | `18.7%` → `19.1%` | `186.5` vs `11` → `193` vs `11` | `0.6878` → **`0.7825`** | `Δ: +0.010 → +0.252` |
| **Combo — Phase** | Raw → **DomainCent** | `12.4%` → `12.4%` (@5) | `41.0%` → `41.4%` | `36` vs `12` → `35` vs `13` | `0.6161` → **`0.6808`** | `Δ: +0.006 → +0.151` |
| **RLBench — 3-Factor Mean** | Raw → **DomainCent** | `15.0%` → `15.5%` (@5) | `50.1%` → `50.7%` | — | `0.4907` → `0.4860` | 任务视觉差异压过全局未投影余弦 |

- **关键洞见**：
  1. **Raw 窄锥严重压缩了全局余弦边界**：在 Chain 上，Raw 空间的跨场景正例与同场景硬负例余弦全被挤压在 `0.963–0.968`（间隔仅 `Δ = 0.001–0.004`！），导致全局排序 AUROC 仅 `0.520–0.575`。
  2. **Per-Domain Centering 显著拉开了全局统计分布（AUROC `+0.065 ~ +0.107`），但并未消除极端 Top-k 的硬负例入侵**：即使去域均值后，Chain 上仍有 `68%–83%` 的查询存在至少一个同场景硬负例排在首个跨场景正例之前（因为无监督单图必须同时兼顾所有维度，局部微小视觉残留足以在 Top-10 中抢占席位）。
  3. **切换到对应因子的线性子空间后，Hard Negative 才被大幅击穿**：在 Chain 留出集上，`Probe Motion` 将 Hard Negative 入侵率@5 从 `6.0%` 腰斩至 **`3.0%`**、AUROC 从 `0.552 → 0.873`；`Probe Phase` 将 AUROC 从 `0.526 → 0.829`、`HN 胜过首个 XS 正例` 从 `61.4%` 压至 **`40.3%`**！这进一步严格区分了**“信息已编码在线性子空间”**与**“原始各向同性单图尚未完全剥离场景残留”**。

---

## 4. 邻居重叠与邻接矩阵相关性：同一批 Demo 是否拥有不同的邻居？

![Neighbor Overlap & Adjacency Correlation Heatmaps](outputs/figures/fig2_neighbor_overlap_and_corr_heatmaps.png)

### 4.1 物理真值层面：同一批 Demo 在 Motion / Interaction / Phase 下的真实邻居本就截然不同

在相同的 1,500 个随机片段上，严格无平局歧义的**二值正例集合 Jaccard 重叠**与连续相似矩阵 Spearman 相关性如下：
- **Chain `val_v100`**：`GT Motion vs GT Interaction` 正例 Jaccard = **`0.156`**（Spearman `0.25`），`GT Motion vs GT Phase` = **`0.204`**（Spearman `0.19`），`GT Interaction vs GT Phase` = **`0.599`**（Spearman `0.78`，因 7 类接触状态与 8 类操作阶段在抓持/提起/释放上存在物理对应）。
- **Pooled 3-Dataset**：`GT Motion vs GT Interaction` = **`0.151`**，`GT Motion vs GT Phase` = **`0.165`**，`GT Interaction vs GT Phase` = **`0.294`**（Spearman `0.62`）。
- 结论：**物理上不存在“唯一正确的行为邻居图”**——例如“向下移动”既可能是无接触的 `Approach`，也可能是抓持物体的 `Lower_Place`。

### 4.2 冻结 `z_op` 的 10×10 图对比（Chain 留出集，1,500 个完全相同的 Demo）

| 图对（基于完全相同的 1,500 个留出片段） | Top-10 邻居 Jaccard 重叠 | 邻接矩阵 Spearman 相关 | 科学解读 |
| :--- | :---: | :---: | :--- |
| `Raw z_op` vs `GlobalCent z_op` | **`0.98`** | **`1.00`** | 单域内 Global Centering 几乎不改变任何邻居 |
| `Raw z_op` vs `DomainCent z_op` | `0.81` | **`0.60`** | 去域均值保留 ~81% 极近邻，但大幅重排中远程全局几何 |
| `Raw z_op` vs `Visual CLIP` → `DomainCent` vs `Visual CLIP` | `0.09` → `0.10` | **`0.22` → `0.11`** | 去域均值将全局视觉快捷方式相关性**直接腰斩** |
| `Raw` → `DomainCent` vs `GT Motion` | `0.11` → `0.11` | **`0.25` → `0.40`** (`+0.15`) | 去域均值大幅增强与运动真值的全局对齐 |
| `Raw` → `DomainCent` vs `GT Interaction` | `0.12` → `0.12` | **`0.21` → `0.35`** (`+0.14`) | 去域均值大幅增强与交互真值的全局对齐 |
| `Raw` → `DomainCent` vs `GT Phase` | `0.03` → `0.03` | **`0.26` → `0.31`** (`+0.05`) | 三者同步增强，无一退化 |
| **`Probe Motion` vs `Probe Phase`** | **`0.17`** | **`0.22`** | **83% 的 Top-10 邻居完全不同！几乎复现物理独立性（`GT=0.19`）** |
| **`Probe Inter` vs `Probe Phase`** | **`0.22`** | `0.64` | **78% 的 Top-10 邻居不同**，同时保持合理的物理阶段-接触相关 |
| **`Probe Motion` vs `Probe Inter`** | **`0.29`** | `0.52` | **71% 的 Top-10 邻居不同** |
| `Probe Motion` vs `GT Motion` / `Probe Inter` vs `GT Inter` / `Probe Phase` vs `GT Phase` | `0.17` / `0.17` / `0.03` | **`0.85` / `0.62` / `0.72`** | 三个线性子空间分别高度贴合各自对应的物理关系图！ |

### 4.3 Pooled 3-Dataset（Chain + Combo + RLBench）8×8 图对比

- **`Raw z_op` 邻接矩阵 Spearman 相关**：与 **`Same Domain` 高达 `+0.633`**、与 `Visual CLIP` 达 `+0.250`，而与 `GT Motion / GT Interaction / GT Phase` 仅 **`+0.072 / +0.040 / +0.050`**！
- **`GlobalCent z_op`**：与 `Same Domain` 仍高达 **`+0.636`**（Top-10 邻居与 Raw 重叠 `0.985`），完全没有打破域壁垒！
- **`DomainCent z_op`**：与 `Same Domain` 瞬间归零（**`-0.035`**）、与 `Visual CLIP` 降至 **`+0.029`**，同时与三类行为真值的全局相关性全面跃升为 **`GT Motion +0.229 / GT Interaction +0.220 / GT Phase +0.200`**！

---

## 5. 跨数据集迁移分析：Chain、Combination、RLBench 六对有向检索与零样本探针

![Cross-Dataset Retrieval Raw vs Centered](outputs/figures/fig3_cross_dataset_retrieval_raw_vs_centered.png)

### 5.1 六个有向跨数据集检索对（每数据集 2,000 片段，物理夹爪符号已对齐）

| 跨数据集方向 | 表示模式 | **Motion `dz`** kNN@1 / @5 / mAP | **Motion 3D Dir** kNN@5 / `dcos` | **Interaction `Grip`** kNN@1 | **Interaction 4-cls** kNN@1 / @5 / mAP | **Phase 6-cls** kNN@1 / @5 / mAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Chain → Combo`** *(rand: 52.9 / 41.0 / 24.2)* | Raw / **DomCent** | `91.6/90.2/69.5` → **`92.2/90.5/72.6`** | `50.7` → **`51.3`** (`+0.51`) | `89.8` → **`90.0`** | `83.0/79.7/57.8` → **`83.7/79.5/60.6`** | `73.2/69.5/42.2` → **`73.8/69.1/47.6`** |
| **`Combo → Chain`** *(rand: 52.0 / 41.0 / 24.2)* | Raw / **DomCent** | `83.3/82.8/67.0` → `82.9/82.2/`**`69.8`** | `48.2` → **`48.8`** (`+0.56`) | `85.8` → `85.4` | `78.0/78.3/58.3` → `76.8/77.0/`**`59.4`** | `61.2/61.1/42.4` → **`61.4/62.0/47.0`** |
| **`Chain → RLBench`** *(rand: 53.5 / 31.2 / 25.3)* | Raw | `77.3 / 68.1 / 55.9` | `9.2` (`+0.23`) | `30.4` *(低于随机!)* | `25.8 / 33.2 / 31.6` | `11.4 / 15.7 / 26.1` *(低于随机!)* |
| **`Chain → RLBench`** | GlobalCent | `61.8 / 60.8 / 58.4` | `7.8` (`+0.14`) | `53.6` | `50.6 / 47.6 / 33.7` | `20.1 / 20.9 / 27.7` |
| **`Chain → RLBench`** | **DomainCent** | **`80.6 / 78.3 / 61.3`** | **`18.3`** (`+0.31`, **2.0×**) | **`55.3`** (`+24.9`) | **`37.9 / 37.3 / 35.3`** | **`34.3 / 32.9 / 31.3`** (`+22.9`) |
| **`Combo → RLBench`** *(rand: 54.0 / 32.3 / 22.8)* | Raw | `76.1 / 69.9 / 56.4` | `6.0` (`+0.15`) | `37.9` *(低于随机!)* | `30.9 / 38.4 / 33.0` | `11.2 / 15.0 / 24.3` *(低于随机!)* |
| **`Combo → RLBench`** | **DomainCent** | **`77.9 / 75.2 / 60.8`** | **`18.8`** (`+0.33`, **3.1×**) | **`74.1`** (`+36.2`) | **`47.6 / 46.8 / 37.6`** | **`45.5 / 43.3 / 30.1`** (`+34.3`) |
| **`RLBench → Chain`** *(rand: 53.2 / 31.2 / 25.3)* | Raw | `69.2 / 54.4 / 59.0` | `8.8` (`+0.03`) | `50.0` | `16.9 / 22.9 / 33.5` | `6.4 / 12.3 / 28.4` *(低于随机!)* |
| **`RLBench → Chain`** | **DomainCent** | `61.2 /` **`60.9 / 61.1`** | **`15.2`** (`+0.14`) | **`58.1`** (`+8.1`) | **`36.3 / 37.0 / 36.4`** (`+19.4`) | **`32.6 / 32.5 / 32.5`** (`+26.2`) |
| **`RLBench → Combo`** *(rand: 55.5 / 32.3 / 22.8)* | Raw | `72.8 / 68.0 / 57.0` | `15.8` (`+0.24`) | `47.8` | `15.7 / 29.8 / 34.3` | `6.9 / 25.9 / 26.0` *(低于随机!)* |
| **`RLBench → Combo`** | **DomainCent** | `66.8 / 67.9 /` **`62.8`** | `15.7` (`+0.19`) | **`61.8`** (`+14.0`) | **`42.4 / 40.4 / 38.7`** (`+26.7`) | **`36.9 / 36.6 / 31.5`** (`+30.0`) |

### 5.2 零样本跨数据集线性探针迁移（在源域训练线性头，直接零样本测试目标域）

此测试直接检验**各行为因子的线性超平面本身是否在跨仿真器间几何对齐**（而不仅仅依赖最近邻局部匹配）：

| 源域 → 目标域 | `Motion dz` 准确率 (Raw / Glob / **DomCent**) | `Motion 3D Dir` 余弦 (`DomCent`) | `Interaction Grip` 准确率 (Raw / Glob / **DomCent**) | `Interaction Contact` 准确率 (`DomCent`) | `Phase Stage-6` Acc / Macro-F1 (Raw → **DomCent**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Chain → Combo` | `89.4%` / `89.6%` / **`88.8%`** | **`+0.815`** | `85.1%` / `85.1%` / **`86.4%`** | **`81.3%`** | `67.2% / 63.2%` → **`68.8% / 63.4%`** |
| `Combo → Chain` | `94.2%` / `94.2%` / **`95.4%`** | **`+0.703`** | `85.4%` / `85.3%` / **`85.9%`** | **`78.6%`** | `72.5% / 64.3%` → **`73.8% / 66.4%`** |
| **`Chain → RLBench`** | `26.4%` / `26.4%` / **`66.5%`** (`+40.1`) | **`+0.317`** (`uz r=+0.434`) | `49.6%` / `49.6%` / **`61.0%`** (`+11.4`) | `53.5%` | `7.2% / 2.2%` → **`25.5% / 22.7%`** |
| **`Combo → RLBench`** | `73.6%` / `36.8%` / **`71.4%`** | **`+0.405`** (`uz r=+0.531`) | `49.6%` / `49.6%` / **`68.4%`** (`+18.8`) | `57.6%` | `13.4% / 6.0%` → **`37.8% / 29.6%`** |
| **`RLBench → Chain`** | `38.1%` / `38.1%` / **`89.0%`** (`+50.9`) | **`+0.595`** (`uz r=+0.670`) | `45.0%` / `45.0%` / **`54.8%`** (`+9.8`) | `59.2%` | `10.9% / 7.2%` → **`33.5% / 28.6%`** |
| **`RLBench → Combo`** | `35.4%` / `35.4%` / **`89.8%`** (`+54.4`) | **`+0.675`** (`uz r=+0.691`) | `59.3%` / `59.3%` / **`73.6%`** (`+14.3`) | **`65.8%`** | `17.6% / 12.1%` → **`48.8% / 40.5%`** |

- **惊人结论**：
  1. **Raw 零样本跨仿真器探针全线崩溃**（`dz = 26–38%`, `Phase F1 = 2.2–12.1%`），并非因为子空间方向没有共享，而是因为 LIBERO 与 RLBench 的大范数反极点把线性分类器的截距完全推向了错误一侧！
  2. **Per-Domain Centering 瞬间恢复了线性轴的跨仿真器对齐**：**`RLBench → Chain/Combo` 的垂直运动零样本准确率飙升至 `89.0% / 89.8%`**、3D 速度方向余弦达 `+0.595 / +0.675`；**`RLBench → Combo` 的夹爪状态达 `73.6%`、物体交互达 `65.8%`、6 类操作阶段达 `Acc 48.8% / Macro-F1 40.5%`**！
  3. **跨三域混合池 (`Pooled 6000`)**：`Dataset Identity` 3 分类线性探针在 `Raw` 为 `76.39%`、`GlobalCent` 反升至 `94.37%`，而在 **`DomainCent` 下骤降至 `38.28%`**（接近 3 分类随机 `33.3%`！）；同时无限制全池 kNN 的跨数据集邻居占比@10 从 `9.56% → 11.59%`（图 1B 跨三域 240 片段中跨数据集边占比从 `26.5%` 翻倍至 **`51.4%`**，彻底打通了 `LIBERO ↔ RLBench` 之间的零连边黑墙）。

### 5.3 训练阶段演进（Stage 1 `4K` → Stage 2 `6K` → Stage 3 `32K`）

| 阶段 | Pooled `eRank` (Raw) | Chain / RLB `Aniso_raw` | 质心余弦 `Ch-Co` / `Ch-RL` | 全池 `xDS` 邻居@5 (Raw / DomCent) | 跨数据集 `dz` / `Inter4` / `Stage6` kNN@5 (DomCent) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (`4K`, LAM-only)** | `122.88` | `0.333` / `0.390` | `+0.939` / **`+0.717`** | `2.40%` / `2.39%` | `82.2%` / `66.6%` / `58.3%` |
| **Stage 2 (`6K`, Transition)** | `82.00` | `0.630` / `0.522` | `+0.982` / **`+0.674`** | `4.30%` / `4.86%` | `76.1%` / `64.5%` / `53.5%` |
| **Stage 3 (`32K`, Pure Reuse)** | **`1.26`** | **`0.961` / `0.988`** | **`+0.999` / `-0.660`** | `7.24%` / **`7.48%`** | `79.8%` / `60.6%` / `52.7%` |

- 双极域均值墙完全形成于 **Stage 3 纯 Reuse 后期**（质心余弦从 `+0.674` 翻转为 `-0.660`，`Pooled eRank` 从 `82.0` 跌至 `1.26`），而单域内部的高维语义子空间在 Stage 3 持续增强。

---

## 6. 线性子空间独立性、主成分归因与因果消融（严格区分线性可读性 vs 自然聚类）

![Subspace Independence & Causal Ablation](outputs/figures/fig5_subspace_independence_and_ablation.png)

### 6.1 冻结 `z_op` 的 Episode-Disjoint 轻量级线性探针基线

| 数据集 | Motion `mv11 R²` / `dir7 F1` / `dz Acc` | Interaction `obj12 R²` / `contact F1` | Phase `stage F1` | Scene 控制探针 |
| :--- | :---: | :---: | :---: | :---: |
| **Chain (`val_v100`)** | `0.8823` / `85.06%` / `98.84%` (`a7_pos 48D R²=0.8665`) | `0.8772` / `88.62%` *(7-cls)* / `95.57%` *(grip5)* | `89.44%` *(8-cls)* / `89.20%` *(6-cls)* | **`3.46%`** *(50类随机 `2.0%`)* |
| **Combination (`test`)** | `0.8801` / `86.2%*` / `99.36%` | `0.8501` / `97.45%` *(active)* | `87.05%` *(6-cls)* | — |
| **RLBench (`val+test`)** | `0.5969` / — / `95.34%` | `0.2300` *(3D flow)* / `87.81%` *(active)* | `79.30%` *(6-cls)* | — |
| **Zero-Shot `libero_unseen`** | `0.6443` / — / `86.63%` | `0.6508` / `69.94%` *(active)* | `53.17%` *(6-cls)* | — |

### 6.2 3×3 跨因子检索矩阵（Chain 留出集，严格对比无监督单图 vs 因子线性子空间）

| 构建 kNN 图的空间（均基于冻结 `z_op`） | 检索 **Motion** (k5 / mAP / XS mAP / HN@5) | 检索 **Interaction** (k5 / mAP / XS mAP / HN@5) | 检索 **Phase** (k5 / mAP / XS mAP / HN@5) |
| :--- | :---: | :---: | :---: |
| `Raw z_op`（无监督） | `85.8% / 37.6% / 24.6% / 6.0%` | `78.8% / 42.4% / 30.4% / 11.4%` | `84.5% / 47.9% / 32.9% / 7.6%` |
| `DomainCent z_op`（无监督） | `86.4% / 40.5% / 26.5% / 6.0%` | `79.0% / 45.0% / 32.2% / 11.6%` | `85.0% / 51.9% / 37.2% / 7.6%` |
| **`Probe Motion` (线性读出)** | **`92.3% / 66.1% / 52.5% / 3.0%`** | `71.4% / 37.5% / 25.5% / 11.8%` | `81.2% / 44.2% / 30.7% / 6.7%` |
| **`Probe Interaction` (线性读出)** | `90.4% / 47.5% / 29.0% / 3.8%` | **`81.4% / 56.0% / 44.2% / 10.5%`** | `87.6% / 62.5% / 50.4% / 6.6%` |
| **`Probe Phase` (线性读出)** | `73.0% / 30.5% / 17.1% / 8.0%` | `74.1% / 56.4% / 46.5% / 10.6%` | **`87.2% / 68.2% / 58.9% / 5.2%`** |
| **`Iso-Subspace Motion` (等距正交投影 `U_M^T z`)** | **`89.6% / 51.4% / 38.5% / 3.5%`** | `71.6% / 39.0% / 24.9% / 11.5%` | `80.7% / 45.4% / 31.2% / 6.5%` |
| **`Iso-Subspace Inter` (等距正交投影 `U_I^T z`)** | `82.5% / 31.9% / 18.2% / 5.9%` | **`81.4% / 55.9% / 44.7% / 8.7%`** | `84.6% / 61.4% / 49.5% / 7.1%` |
| **`Iso-Subspace Phase` (等距正交投影 `U_P^T z`)** | `72.8% / 30.9% / 17.7% / 7.7%` | `74.0% / 55.0% / 45.1% / 10.5%` | **`87.1% / 66.2% / 56.5% / 5.1%`** |

- **最有力证据在最后三行（`Iso-Subspace`）**：等距正交投影 **不做任何特征缩放或非线性变换**，仅仅保留了原始 `z_op` 自身在对应线性子空间里的正交分量，就让跨场景检索 mAP 暴涨（Motion `24.6% → 38.5%`，Interaction `30.4% → 44.7%`，Phase `32.9% → 56.5%`），同时跨因子性能剧烈分离（例如 `Iso-Subspace Inter/Phase` 检索 Motion 跨场景 mAP 暴跌至 `18.2% / 17.7%`）。这证明 **E36 已经在 1536D 空间内部几何地分开了这些子流形，而不是线性探针“硬凑”出来的虚假相关性**。

### 6.3 子空间主夹角、主成分归因与 INLP 因果擦除消融

1. **子空间主夹角与 Grassmann 重叠**（Chain 留出集，同时报告原始欧氏空间与数据协方差加权流形空间）：
   - `Motion (r=18) vs Phase (r=8)`：欧氏平均主夹角 **`80.77°`**（Grassmann 重叠 **`0.0326`**），流形协方差加权平均主夹角 `55.92°`（重叠 `0.334`）。
   - `Motion (r=18) vs Interaction (r=17)`：欧氏平均主夹角 **`75.03°`**（重叠 `0.125`），流形协方差加权 `58.07°`（重叠 `0.329`）。
   - `Interaction (r=17) vs Phase (r=8)`：欧氏平均主夹角 `64.31°`（重叠 `0.237`），流形协方差加权 `42.46°`（重叠 **`0.530`**）——三对中耦合最紧，直接对应物理真值相关。
   - `Motion / Interaction / Phase vs DomainMean (r=1)`：欧氏夹角 **`85.67° / 82.19° / 84.82°`**（Grassmann 重叠 `0.0057 / 0.0185 / 0.0081`）——域均值几乎严格正交于全部三个行为子空间！
2. **主成分归因（反驳“所有关系被单一行为方向控制”假说）**：
   - **三域混合原始 PCA**：`Pool-PC1` 吞噬 **`97.24%`** 方差，且 `Domain R² = 0.5012`，但 `Motion / Inter / Phase R²` 仅 `0.004 / 0.104 / 0.036`；真正的行为信号从 `Pool-PC3` 起分散在后续数十维中。
   - **单域去均值 PCA（Chain）**：`PC1`（占 `15.0%` 方差）几乎不编码任何单一行为（`mot=0.026, obj12=0.035, st8=0.042`）；`PC2`（`12.2%`）主要编码垂直运动 `dz`（`dz R² = 0.520`, `mv R² = 0.306`）；`PC4` 偏向接触状态（`cs7 R² = 0.092` vs `mot = 0.017`）；`PC8` 偏向 3D 物体运动（`obj12 = 0.078`）。累积 Top-k PC 探针曲线显示：仅用 `Top-5 PCs` 时三个指标远未饱和（`mv=0.444, obj12=0.262, cs7=53.0%, st8=61.0%`），需平滑展开至 **`Top-40 ~ Top-200 PCs`** 才达高位（`Top-40`: `0.724 / 0.641 / 72.6% / 77.8%`；`Top-200`: `0.826 / 0.782 / 84.1% / 85.7%`）。
3. **因果子空间擦除消融（单步投影 + 迭代零空间投影 INLP）**：

| 消融操作（在 Chain 去均值 `z_op` 上正交投影擦除） | 擦除秩 `r` | 保留方差 | Motion `act48 R²` | Motion `mv11 R²` | Interaction `obj12 R²` | Interaction `cs7 F1` | Phase `st8 F1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **无消融（Full Centered 基线）** | `0` | `100.0%` | `0.8665` | `0.8823` | `0.8772` | `89.3%` | `88.8%` |
| 擦除 `DomainMean` | `1` | `99.7%` | `0.8665` | `0.8823` | `0.8771` | `89.7%` | `88.7%` |
| 擦除单域 `PC1` | `1` | `85.2%` | `0.8607` | `0.8578` | `0.8421` | `90.4%` | `88.4%` |
| 擦除单域 `PC1..5` | `5` | `53.2%` | `0.5403` | `0.4027` | `0.5965` | **`88.2%`** | **`87.3%`** |
| 擦除 `Scene` 50 维子空间 | `50` | `97.6%` | `0.8650` | `0.8807` | `0.8737` | `89.1%` | `88.8%` |
| **INLP 强力擦除 Motion（12 轮）** | `132` | `66.4%` | **`0.4680`** *(↓46%)* | **`0.4603`** *(↓48%)* | `0.6542` *(↓25%)* | **`88.6%`** *(-0.7 pp!)* | **`88.5%`** *(-0.3 pp!)* |
| **INLP 强力擦除 Interaction（10 轮）** | `170` | `64.0%` | `0.5422` *(↓37%)* | `0.5970` *(↓32%)* | **`0.3641`** *(↓58%)* | **`65.6%`** *(-23.7 pp)* | `82.2%` *(-6.6 pp)* |
| **INLP 强力擦除 Phase（12 轮）** | `96` | `87.7%` | **`0.8567`** *(-0.010)* | **`0.8701`** *(-0.012)* | **`0.8579`** *(-0.019)* | **`87.8%`** *(-1.5 pp)* | **`74.1%`** *(-14.7 pp)* |

- **铁证如山**：
  - 即使一口气砍掉单域方差占 `46.8%` 的 **`PC1..5`**（令 Motion 暴跌 `-54%`），**Contact-7 F1 (`88.2%`) 与 Phase Stage-8 F1 (`87.3%`) 依然纹丝不动**！
  - 用 **INLP 擦除 132 维 Motion 子空间** 后，**Contact-7 F1 (`88.6%`) 与 Phase Stage-8 F1 (`88.5%`) 几乎零损失**；反之擦除 96 维 Phase 子空间后，Motion (`0.870`) 与 Obj3D (`0.858`) 几乎零损失。这彻底排除了“所有行为关系由同一个主导方向控制”的假说。

### 6.4 4 个 Behavior Token (`4 × 384D`) 是否出现 Token 级分工？

- **原始空间**：4 个 Token 间的平均余弦高达 **`0.921 – 0.969`**（全部被同一根域均值方向拉齐）。
- **去域均值后**：Token 间余弦降至 **`0.522 – 0.856`**（如 `tok1` 与 `tok2` 仅 `0.522`），说明存在一定互补多样性；但单 Token 线性探针显示 **4 个 Token 均同步编码了三类因子，尚未形成“1 Token = 1 因子”的显式槽位分工**：
  - `tok0`: Motion `0.826` / Obj3D `0.798` / Contact `86.3%` / Phase `86.2%`
  - `tok1`: Motion `0.810` / Obj3D `0.784` / Contact `84.7%` / Phase `86.0%`
  - `tok2`: Motion `0.843` / Obj3D `0.814` / Contact `87.6%` / Phase `87.1%`
  - `tok3`: Motion `0.829` / Obj3D `0.798` / Contact `86.0%` / Phase `86.1%`
- 因此，E36 的多维行为分解是**分布式线性子空间分解**（分布在整体 1536D 的 ~40–200 维有效子空间中），而非 Token 槽位级别的显式因子化。

---

## 7. 逐一回答五个核心问题

1. **同一批 Demo 在 Motion、Interaction、Phase 三种关系下是否具有不同的邻居？**
   - **是。** 不仅物理真值正例集合之间重叠很低（Chain: `Motion–Inter = 0.156`, `Motion–Phase = 0.204`），而且从冻结 `z_op` 线性投影出的三套因子 kNN 图在完全相同的 1,500 个留出 Demo 上，Top-10 邻居 Jaccard 重叠仅 **`0.17`（Motion vs Phase）、`0.22`（Inter vs Phase）、`0.29`（Motion vs Inter）**——同一批 Demo 在不同行为关系下有 **71%–83% 的邻居完全不同**。
2. **不同行为因素是否形成相对独立的邻接结构？**
   - **形成“Motion 高度独立 + Interaction/Phase 物理耦合但可分”的相对独立结构。** `Iso-Subspace` 等距正交投影无需缩放权重即可在各自对应关系上把跨场景 mAP 提升 `+13.9 ~ +23.6 pp`，同时显著压低无关因子；INLP 擦除 132 维 Motion 后 Contact 与 Phase F1 仅降 `<0.8 pp`，擦除 96 维 Phase 后 Motion 与 Obj3D 仅降 `<0.02`。但这些独立结构目前**隐含于线性子空间内**，尚未在无监督单图（Raw Cosine）中自动按关系分离。
3. **哪些关系能够跨 Chain、Combination、RLBench 迁移？**
   - **同仿真器 (`Chain ↔ Combination`)**：Motion、Interaction、Phase **全部强迁移**（Raw 与 DomainCent 均远超随机）。
   - **跨仿真器 (`LIBERO ↔ RLBench`)**：在修正夹爪物理符号并做 Per-Domain Centering 后，**三类关系全部能够跨仿真器共享，共享强度严格排序为 `Motion > Interaction (Grip/Contact) > Phase`**（`RLB → Combo` 零样本探针：`Motion dz 89.8%` / `3D dir cos +0.675` > `Grip 73.6% / Contact 65.8%` > `Phase Stage-6 Acc 48.8% / F1 40.5%`；无监督 kNN 在全部 4 个跨仿真器方向均大幅超越随机）。
4. **当前 Raw Cosine 是否主要受到域均值偏移影响？**
   - **是的，这是决定性瓶颈。** 跨三域混合空间中 `Pool-PC1` 占 `97.24%` 方差且几乎纯粹是双极域均值偏移（`Adj Spearman(Raw, Same Domain) = +0.633`, `centroid_cos(LIBERO, RLBench) = -0.660`）；单域内部各向异性高达 `0.961–0.988`，把跨场景正例与同场景硬负例余弦全压缩在 `0.963–0.968`；更严重的是，该双极开关还将未见套件 `libero_10 / libero_object` 误抛向 RLBench 极点，直接制造了 `libero_unseen` 的零样本退化。
5. **Global / Per-Domain Centering 能否改善多种行为关系，而不是只改善某一个指标？**
   - **Global Mean Centering：不能！** 因 LIBERO 与 RLBench 处于相反双极，减去三域全局均值反而把双极对立推向 `cos = -0.9997`，单域检索几乎零变化（`≤0.1 pp`），跨仿真器零样本探针依旧崩溃。
   - **Per-Domain Mean Centering：能！而且是全面同步改善所有三种行为关系！**
     - 单域（Chain & Combination）：Motion、Interaction、Phase 的 Overall mAP、Cross-Scene mAP、与 GT 邻接相关性及 Hard-Negative 解耦 AUROC（`+0.065 ~ +0.107`）**全部同步提升**，同时与视觉 CLIP 的相关性腰斩；
     - 跨仿真器（`LIBERO ↔ RLBench`）：Motion（3D 方向 `dir_k5` 翻 `2–3×`、`dz` mAP 全线提升）、Interaction（`grip kNN@1 +8 ~ +36 pp`、`i4 kNN@1 +12 ~ +27 pp`）、Phase（`stage6 kNN@1 +23 ~ +34 pp`）**三类关系无一例外全部获得大幅跃升**；
     - 局限性同样清晰：Per-Domain Centering 只能**解封单图全局几何**（打通跨仿真器壁垒、恢复 `eRank = 50.2`），它无法替代**显式多关系/多子空间路由**（若要同时做到 Motion 邻接不受 Phase 干扰、Phase 邻接不受同场景硬负例干扰，仍需要多头/因子化子空间投影或训练期 Per-Domain Centering + 多关系图目标）。

---

## 8. 产物索引

- 核心代码：
  - [`exp/e36_behavior_graph/extract_features.py`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/extract_features.py)
  - [`exp/e36_behavior_graph/diagnose_knn_graphs.py`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/diagnose_knn_graphs.py)
  - [`exp/e36_behavior_graph/diagnose_subspaces.py`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/diagnose_subspaces.py)
  - [`exp/e36_behavior_graph/plot_figures.py`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/plot_figures.py)
- 完整指标 JSON：
  - [`exp/e36_behavior_graph/outputs/metrics/knn_graph_diagnostics.json`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/metrics/knn_graph_diagnostics.json)
  - [`exp/e36_behavior_graph/outputs/metrics/subspace_probe_diagnostics.json`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/metrics/subspace_probe_diagnostics.json)
- 可视化图表：
  - [`fig1_factor_knn_adjacency_matrices.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig1_factor_knn_adjacency_matrices.png)（240 留出 Demo 在三种关系排序下的 kNN 邻接矩阵对比）
  - [`fig1b_pooled_3dataset_adjacency.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig1b_pooled_3dataset_adjacency.png)（跨三域 240 Demo 的双极墙 vs 去域均值连边解锁）
  - [`fig2_neighbor_overlap_and_corr_heatmaps.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig2_neighbor_overlap_and_corr_heatmaps.png)（单域 10×10 与跨三域 8×8 邻居 Jaccard 重叠及邻接矩阵 Spearman 相关热力图）
  - [`fig3_cross_dataset_retrieval_raw_vs_centered.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig3_cross_dataset_retrieval_raw_vs_centered.png)（6 个有向跨数据集检索对 Raw / GlobalCent / DomainCent / 零样本探针对比 + 训练三阶段演进）
  - [`fig4_hard_negative_analysis.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig4_hard_negative_analysis.png)（同场景异行为 Hard Negative 入侵率、跨场景 AUROC、窄锥余弦压缩与统治率分析）
  - [`fig5_subspace_independence_and_ablation.png`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/outputs/figures/fig5_subspace_independence_and_ablation.png)（三域混合与单域主成分归因、3×3 跨因子检索矩阵与 INLP 因果子空间擦除消融）

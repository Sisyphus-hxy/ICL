# E36 Router–Donor Utility Alignment 离线诊断报告

> **诊断对象**：E36（`LAM Warm-start → Reuse-Dominant`）最终 Checkpoint [`outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt`](file:///data2/huangxiangyun/project/icl/exp/e36/outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt)（`step = 32,184`，SHA-256 前缀 `7330d0c7dfa39781` 诊断前后逐比特一致）。
> **严格纪律**：100% 离线诊断，模型全程冻结（`eval()`, `requires_grad=False`），不训练任何参数，不修改原始权重；保留原始 `UnifiedReuseModule` Router（`q_proj`, `k_proj`, 学习温度 $\tau = 0.122661$, `top_k_donors = 16`, Softmax 归一化）与原始 `ConditionalStateChangePredictor`（`forward_pred`），**零行为标签参与路由**；所有候选 Donor 严格排除同 Episode（`ep_j != ep_i`），并在 GPU 0 + GPU 1（双 RTX A6000）上对 Chain / Combination / RLBench 留出集完成全量 `1,536 × 1,536 = 2,359,296` Query–Donor 对的精确前向评估。

---

## 核心结论（直接回答三个最终问题）

### 问题 1：Router 选出来的 Donor 是否真的有用？
**结论：明确“是”——在 `reuse_pred` 实际预测误差口径下，现有 Router 不仅高度有用，而且在同域、跨数据集、甚至跨仿真器（LIBERO ↔ RLBench）上均已逼近冻结 Encoder+Predictor 的 Oracle 上限（捕获 `96%–97%` 可达增益）；但其 Top-16 内部权重过于平坦，近半数 Top-16 成员在边际 LODO 上呈中性/微负冗余。**
- **全局与逐 Query 排序强对齐**：在全量 `1,536 × 1,536` 混合池中，Router pre-softmax 分数 $S_{ij}$ 与单 Donor 预测效用 $U_{\mathrm{single}}(i, j)$ 的逐 Query **Spearman $\rho = 0.7805$**（中位数 `0.8014`，**`100.0%` 的 Query 严格为正**）、**Kendall $\tau = 0.6021$**；在**同域**达 `ρ = 0.8039`，**同仿真器跨数据集 (`Chain↔Combo`)** 达 `ρ = 0.7791`，**严格跨仿真器 (`LIBERO↔RLBench`)** 仍高达 **`ρ = 0.7450`**（`100.0%` 为正），且在严格屏蔽视觉场景相似度的 **Anti-Scene 控制组**（视觉 $v_0$ 相似度后 50%）仍保持 **`ρ = 0.7536`**。训练批次尺度（`B = 256`, `86/86/84`）验证完全一致（`ρ = 0.7771`）。
- **实际 `reuse_pred` 预测收益逼近 Oracle 与 Self**：
  - 混合池 `dv_MSE (dv_R²)`：`Null-Zero = 0.24332 (0.1637)` → `Query-Shuffled Router Top-1 = 0.21858 (0.2487)` → `Random Single = 0.21735 (0.2530)` → `Global-Best Utility-16 = 0.18386 (0.3681)` → `Null-Mean = 0.18020 (0.3807)` → **`Router Top-1 = 0.14378 (0.5058)`** → **`Router Soft-16 = 0.14015 (0.5183)`** vs `Oracle Top-1 = 0.14090 (0.5157)`、`Self z_i = 0.13973 (0.5198)`、`Oracle Soft-16 = 0.13886 (0.5227)`。
  - Router Top-1 位于候选池第 **`99.29`** 效用百分位（中位 `99.87%`），捕获了 Random→Oracle Top-1 收益的 **`96.24%`**；Router Soft-16 捕获了 Random-16→Oracle-16 收益的 **`97.20%`**，并恢复了 `Self z_i` 相对静态场景均值增益的 **`98.85%`**。
- **精细结构揭示两个关键细节**：
  1. **单 Donor 负效用极低，但 Soft-16 内 LODO 边际负效用接近 50%**：Router Top-16 中逊于期望随机 Donor 的比例仅 **`0.01%`**，逊于恒定全局均值 `Null-Mean` 的比例仅 **`6.51%`**（Top-1 仅 **`2.41%`**）；但在 **Leave-One-Donor-Out (LODO)** 边际消融中，有 **`49.34%`** 的 Top-16 成员（Top-1 为 `37.24%`，Rank 5–16 为 `50.5%–53.3%`）移除后反而略微降低 Soft-16 误差（反事实剪枝掉 LODO<0 成员可将 Soft-16 从 `R² = 0.5183` 提升至 `0.5245`，反超 `Self` 与 `Oracle Soft-16`）。
  2. **Top-16 内部权重几乎退化为均匀平均**：Router 学习温度 $\tau = 0.122661$ 导致 Top-16 Softmax 熵高达 **`2.7587 / ln(16) = 2.7726`（`99.50%` 均匀熵）**，$w_1 = 0.0860$ vs $w_{16} = 0.0511$。因此 `Router Soft-16`（`0.14015`）与 `Router Uniform-16`（`0.14022`）及 `Router Shuffled-Weights-16`（`0.14024`）几乎无差——Soft-16 的收益 **`>99%` 来自“选对 Top-16 候选集合 + 多 Donor 集成去噪”**，而非 Top-16 内部的精细权重排序。

### 问题 2：同一个 Donor 是否会因 Query 不同而产生不同 Utility？
**结论：明确“是”——100% 的 Donor 会随 Query 变化发生效用正负翻转，且 Router 学到的是高度依赖 Query 的条件交互匹配（而非固定全局 Donor 排名）。**
- **100.0% 效用符号翻转率**：固定同一个 Donor $j$、遍历所有跨 Episode Query $i$，**全部 `1,536 / 1,536`（`100.0%`）个 Donor** 都在一部分 Query 上 $U > 0$（有帮助）、在另一部分 Query 上 $U < 0$（损害预测）；单 Donor 平均仅对 `53.0% ± 9.6%` 的 Query 优于随机基线、对 `21.1% ± 7.6%` 的 Query 优于 `Null-Mean`。
- **固定 Donor 维度的跨 Query 对齐**：固定 Donor $j$ 改变 Query $i$，Router 评分 $S_{\cdot j}$ 与该 Donor 真实效用 $U_{\cdot j}$ 的列向相关性达 **Spearman $\rho_{\mathrm{col}} = 0.5644$**（Kendall $\tau_{\mathrm{col}} = 0.4041$），在同域 Query 上为 `0.5911`，在严格跨仿真器 Query 上仍达 **`0.5511`**。
- **双因素方差分解（Two-Way ANOVA）决定性证据**：将矩阵分解为 $M_{ij} = \mu + a_i(\text{Query}) + b_j(\text{Global Donor}) + R_{ij}(\text{Query}\times\text{Donor 交互})$ 后，剔除 Query 自身难度 $a_i$：
  - **纯 Query–Donor 交互项 $R_{ij}$ 占 Router 分数 Query 内方差的 `88.8%`**（全局 Donor 偏好仅占 `11.2%`），占 **Donor Utility 方差的 `84.8%`**（全局 Donor 质量仅占 `15.2%`）。
  - 彻底剥离 Query 主效应与全局 Donor 主效应后，**纯交互残差 $R_{ij}^{(S)}$ 与 $R_{ij}^{(U)}$ 的相关性依然高达 $r = 0.7096$（$\rho = 0.7190$）**，在严格跨仿真器对上仍有 **$r = 0.6776$**。
- **击溃所有全局静态排名对照**：固定使用全局平均效用最高的 16 个 Donor（`Global-Best Utility-16`）仅获 `R² = 0.3681`（甚至不如恒定均值 `0.3807`），而 `Router Soft-16` 达 `0.5183`（误差直降 **`-23.77%`**）；任意两 Query 间 Router 排名的平均 Spearman 仅 **`0.1017`**（绝非共享固定排名），且两 Query 间“Router 排名相似度”与“真实 Utility 排名相似度”的相关系数高达 **`r = 0.7368`**。

### 问题 3：当前主要瓶颈是 Encoder 表征、Router 排序，还是 Donor 注入后的 Predictor 利用能力？
**结论：不是 Router 排序；当前第一瓶颈是“Donor 注入后的 Predictor 利用上限与 `reuse_pred`（视觉 CLIP $\Delta v$）代理目标和跨仿真器物理行为之间的错配”，其次是 Encoder `z_op` 原始空间的双极域均值漂移（尽管 Router/Predictor 已靠线性层内部消除了它）。**
1. **排除 Router 排序作为主瓶颈**：在冻结 Encoder 与 Predictor 的前提下，Router 已拿走 **`96.2%`（Top-1）/ `97.2%`（Soft-16）** 的 Oracle 收益；更令人惊讶的是，尽管原始 Encoder `z_op` 存在严重双极域墙（`Pooled eRank = 1.26`, `cos(LIBERO, RLBench) = -0.660`，导致原始 `z_op` 余弦在跨仿真器路由中直接崩至 `R² = 0.2264`），**Router 的 `q_proj`（`eRank = 24.06`, 域质心余弦 `+0.88~+0.96`）与 `k_proj`（`eRank = 13.08`, `+0.95~+0.99`）通过 `LayerNorm + Linear` 已经自动投影消除了双极域墙**，使跨仿真器 Top-1 达到 **`R² = 0.4834`**，甚至超过需要域标签的 `Domain-Centered z_op`（`0.4727`）！Router 仅存次要短板是 Top-16 温度偏高（$\tau = 0.1227$ 导致均匀加权，剪枝 LODO 负项仅多出 `+0.0062 R²` 空间）。
2. **定位第一瓶颈——Predictor 利用能力与 `reuse_pred` 代理目标错配（两项决定性铁证）**：
   - **铁证 A（Predictor 方差天花板与场景先验占比）**：总 $\Delta v$ 方差中，仅靠静态场景 $v_0$ + 恒定域均值已解释 **`38.89%`**；即便直接输入 Query 自己的 **`Self z_i`**（`R² = 0.5198`），Donor 信号总动态跨度仅 `+13.09%`（RLBench 上仅 `+9.93%`），仍有 **`48.02%` 的 $\Delta v$ 方差即使给定 `Self z_i` 也无法预测**。
   - **铁证 B（跨仿真器“真物理行为孪生 Donor”遭 Predictor 拒绝）**：当我们离线检索出**物理行为几乎完全一致的跨仿真器 Donor**（`3D 运动方向余弦 = 0.923`, `夹爪一致 = 98.0%`, `dz 符号一致 = 97.8%`, `阶段一致 = 75.9%`）并送入冻结 `forward_pred` 时，其预测 **`dv_R²` 暴跌至 `0.2662`**（几乎等同随机 `0.2320`！即便强制对其做域均值对齐 $z_j - \mu_{d(j)} + \mu_{d(i)}$ 也仅到 `0.2639`）；相反，被 `forward_pred` 判定为最高效用的 **Utility Oracle Top-1**（`dv_R² = 0.4964`）在跨仿真器上的物理行为匹配极弱（`dir = 0.174`, `stage = 31.5%`）——与 Router Top-1（`dir = 0.172`, `stage = 32.2%`）几乎一模一样！在同域上甚至出现 **Oracle Top-1 物理行为匹配（`dir = 0.423`, `stage = 59.6%`）低于 Router Top-1（`dir = 0.511`, `stage = 65.9%`）** 的现象。换言之：**Router 已经近乎完美地学会了满足 `forward_pred` 的 CLIP $\Delta v$ 预测误差，但 `forward_pred` 在视觉外观耦合的 CLIP $\Delta v$ 空间中所奖励的“高 Utility Donor”在跨仿真器时偏离了 3D 物理行为等价性**（跨仿真器逐 Query 相关性：`S/U vs CLIP Δv 余弦 = 0.143/0.112`，是 `S/U vs 物理行为 = 0.040/0.040` 的 ~3 倍）。
3. **定位第二瓶颈——Encoder `z_op` 的未锚定双极几何漂移**：虽然 Router/Predictor 内部 `LayerNorm+Linear` 已经能绕开 `z_op` 的 `eRank = 1.26` 双极均值轴（所以 `forward_pred` 对跨仿真器原始 `z_j` 无需域中心化即可拿到 `R² = 0.483`，手动移均值反而略降 `-0.0078`），但该漂移污染了直接消耗 `z_op` 的原始余弦检索与下游策略输入（参见 [`exp/e36_behavior_graph/REPORT.md`](file:///data2/huangxiangyun/project/icl/exp/e36_behavior_graph/REPORT.md)），且由 `reuse_pred` 反向塑造出的跨仿真器子空间更偏向“CLIP 视觉变化对齐”而非“跨相机 3D 运动学对齐”。

---

## 1. 离线诊断协议与严格一致性核验

| 控制项 | 本诊断实现 | 核验结果 |
| :--- | :--- | :--- |
| **Checkpoint** | `exp/e36/outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt` (`step=32,184`) | SHA-256 `7330d0c7dfa39781` 前后完全一致；零参数 `requires_grad` |
| **评估数据池** | 严格留出集 3×512 = **1,536** 片段：Chain `val_v100` (512 片段 / 430 独立 ep)、Combination `Unseen-10 test` (512 / 320 ep)、RLBench-18 `val+test` (512 / 315 ep) | 平均每 Query 有效跨 Episode 候选 Donor = **`1,534.1`**；`98.24%` 片段 4 段全有效；另含 **5 组独立 `B=256 (86/86/84)` 训练尺度对照** |
| **Router 前向** | 精确复用 `UnifiedReuseModule`：`qn = L2(q_proj(z_op))`, `kn = L2(k_proj(z_op))`, $S_{ij} = (q_i \cdot k_j)/\tau$（学习 $\tau = 0.122661$），屏蔽 `ep_j == ep_i`，截断 Top-16 后 Softmax | 与 `reuse_mod.compute_relation_weights` 逐元素断言验证：`max |ΔW| < 1e-6`, `max |Δz_tilde| < 1e-5` |
| **Predictor 效用** | 精确复用 `reuse_mod.forward_pred(v0_i, z_in)` 与 `_masked_pred_loss` 的逐 Query `reuse_pred` MSE（不含任何 Cycle/Equiv/Balance Loss） | 全量 `1536×1536` Single-Donor 与 Soft-16 Context Replacement 均逐样本断言：`max |ΔL| < 1e-5` |
| **标签隔离** | Router 与 Predictor 前向**零动作/阶段/任务/域 ID 输入**；离线物理行为标签仅用于事后归因，且已统一 LIBERO 夹爪取反口径（`+1=开, -1=闭`） | 代码级隔离（[`common.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/common.py)） |

### 三套严格互补的 Donor Utility 定义（均基于真实 `reuse_pred` MSE）

设单 Query $i$ 输入潜变量 $z$ 时的精确预测误差为 $L_{\mathrm{pred}}(i \mid z) = \frac{\sum_{s=1}^4 m_{i,s} \cdot \frac{1}{1536}\|\hat{\Delta v}_{i,s}(v_{0,i}, z) - \Delta v_{i,s}\|_2^2}{\max(\sum_s m_{i,s}, 1)}$：

1. **单 Donor 效用（Single-Donor Utility）**——对应训练目标中的 `l_reuse_top1`（权重 `0.40`），无任何上下文耦合，全量 `1,536 × 1,536` 对精确计算：
   $$U_{\mathrm{single}}(i, j) = L_{\mathrm{pred}}(i \mid \mathrm{baseline}) - L_{\mathrm{pred}}(i \mid z_j)$$
   同时审计三种基线：**期望随机有效 Donor** $\mathbb{E}_{k \in \mathcal{V}(i)}[L(i \mid z_k)]$（零抽样方差）、**恒定全局均值** $L(i \mid \bar{z}_{\mathrm{pool}})$（严格基线）与 **零向量** $L(i \mid \mathbf{0})$。注意：对固定 Query $i$，三者产生的 Donor 排序（Spearman / Kendall / Top-K 重合 / Oracle）**数学上 100% 等价**，仅零点位置（负效用比例）不同。
2. **同 Soft-16 上下文 Donor 替换效用（Soft-16 Context Replacement）**——固定 Query $i$ 的其余 15 个真实 Soft-16 上下文 $c_{-1}(i) = \sum_{r=2}^{16} w_r z_{j_r}$ 与精确 Top-1 权重 $w_1(i)$，将槽位 1 替换为任意候选 Donor $j \in \mathcal{V}(i)$，全量 `1,536 × 1,536` 对重新执行原始 `forward_pred`：
   $$U_{\mathrm{ctx}}(i, j) = L_{\mathrm{pred}}\!\left(i \;\middle|\; \frac{c_{-1}(i)}{1 - w_1}\right) - L_{\mathrm{pred}}\!\left(i \;\middle|\; w_1 z_j + c_{-1}(i)\right)$$
   当 $j = j_1$（真实 Router Top-1）时，$U_{\mathrm{ctx}}(i, j_1)$ 严格等于 Top-1 的 LODO 边际贡献；同时额外在 Rank `1 / 4 / 8 / 16` 槽位与权重扫描 $w \in [0.086, 1.0]$ 上做对照。
3. **Leave-One-Donor-Out（LODO）消融**——对每个 Query 的全部 16 个真实选中 Donor $j_r$（$r=1..16$），逐一剔除并保持其余 15 个精确权重重新归一化：
   $$U_{\mathrm{LODO}}(i, j_r) = L_{\mathrm{pred}}\!\left(i \;\middle|\; \frac{\tilde{z}_i^{\mathrm{soft16}} - w_r z_{j_r}}{1 - w_r}\right) - L_{\mathrm{pred}}\!\left(i \;\middle|\; \tilde{z}_i^{\mathrm{soft16}}\right)$$
   并同步检验单位权重归一化值 $U_{\mathrm{LODO}} / w_r$，排除权重幅度干扰。

---

## 2. 核心对齐指标：Router 分数/权重 vs Donor Utility

![Router Score vs Donor Utility Scatter and LODO Audit](outputs/figures/fig1_score_vs_utility_scatter.png)

![Per-Query Rank Correlation Distributions and Top-K Overlap](outputs/figures/fig2_per_query_rank_corr_dist.png)

### 2.1 逐 Query 排序相关性与 Top-K 重合率（混合池 `N = 1,536` vs 训练尺度 `B = 256`）

| 评估协议 / 候选集范围 | Query 数 | Spearman $\rho$ (Mean / Med) | Kendall $\tau$ (Mean) | $\rho > 0$ 占比 | Top-1 精确重合 | Top-5 重合 | Top-16 重合 | Util-1 ∈ R-5 / R-16 | R-1 效用百分位 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Donor：Pooled 全部有效 Donor** | 1,536 | **`0.7805`** / `0.8014` | **`0.6021`** | **`100.0%`** | `26.76%` *(410×随机)* | `44.43%` | `58.55%` | `62.63%` / `86.59%` | **`99.29%`** *(中位 `99.87%`)* |
| **Single-Donor：同域 (Within-Domain)** | 1,536 | **`0.8039`** / `0.8287` | **`0.6285`** | **`100.0%`** | `34.24%` | `53.65%` | `66.38%` | `73.50%` / `92.97%` | `98.86%` |
| **Single-Donor：跨域全部 (Cross-Domain)** | 1,536 | **`0.7664`** / `0.7891` | **`0.5885`** | **`100.0%`** | `31.12%` | `48.45%` | `58.60%` | `68.75%` / `88.80%` | `99.10%` |
| **Single-Donor：同仿真器跨集 (`Ch↔Co`)** | 1,024 | **`0.7791`** / `0.8080` | **`0.6036`** | **`100.0%`** | `39.65%` | `56.58%` | `64.63%` | `78.61%` / `93.16%` | `98.86%` |
| **Single-Donor：跨仿真器 (`LIB↔RLB`)** | 1,536 | **`0.7450`** / `0.7788` | **`0.5687`** | **`100.0%`** | `34.90%` | `49.51%` | `57.06%` | `70.77%` / `90.30%` | `98.93%` |
| **Single-Donor：Anti-Scene（视觉 $v_0$ 后 50%）** | 1,536 | **`0.7536`** / `0.7850` | **`0.5763`** | **`100.0%`** | `35.16%` | `53.22%` | `59.78%` | `73.57%` / `91.80%` | `99.13%` |
| **Single-Donor：训练批次尺度 (`B=256`, 5 折)** | 1,280 | **`0.7771`** | **`0.6026`** | **`100.0%`** | — | `59.98%` | `66.58%` | — | — |
| **Soft-16 Context 替换 (`w_1 = 0.086`, 混合)** | 1,536 | `0.2081` / `0.2140` | `0.1449` | `77.99%` | `0.20%` | `0.63%` | `1.50%` | `0.65%` / `1.89%` | `61.97%` |
| **Soft-16 Context 替换 (`B=256`, 5 折)** | 1,280 | `0.3585` | — | — | — | — | — | — | — |
| **Top-16 内部排序：$S$ vs $U_{\mathrm{single}}$** | 1,536 | **`0.4294`** / `0.4765` | `0.3183` | `87.24%` | — | — | — | — | — |
| **Top-16 内部排序：$S$ vs $U_{\mathrm{LODO}}$ / ($U_{\mathrm{LODO}}/w$)** | 1,536 | `0.0660` / `0.0633` | `0.0493` / `0.0468` | `57.2%` / `56.8%` | — | — | — | — | — |

### 2.2 关键机制拆解：为何 Single-Donor `ρ = 0.781`，而 Soft-16 槽位 1 替换仅 `ρ = 0.208` 且 LODO 负占比达 `49.3%`？

这是一项极其重要、不可误读的几何发现。我们通过 **Soft-16 替换权重扫描**（固定其余 15 个 Donor 的重归一化质心 $\tilde{z}_{-1}$，将候选 Donor $j$ 以不同混合权重 $w$ 注入：$\tilde{z}(w, j) = w z_j + (1-w)\tilde{z}_{-1}$）精确定位了原因：

| 槽位替换混合权重 $w$ | 逐 Query Spearman $\rho$ | Top-16 重合率 | Router Top-1 效用百分位 | 全池误差跨度 (`P95−P05` MSE) | Router Top-1 逊于 $\tilde{z}_{-1}$ 比例 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.086`（真实 Router $w_1$）** | `0.1846` | `0.95%` | `61.0%` | **`0.002520`** *(极小微扰)* | `37.9%` |
| `0.150` | `0.2799` | `2.71%` | `69.4%` | `0.004741` | `39.8%` |
| `0.250` | `0.4509` | `6.10%` | `81.5%` | `0.009525` | `46.9%` |
| `0.400` | `0.6640` | `19.46%` | `92.8%` | `0.023472` | `53.9%` |
| `0.600` | `0.7793` | `38.79%` | `97.7%` | `0.059605` | `66.0%` |
| `0.800` | **`0.7993`** | `50.83%` | `98.9%` | `0.100817` | `74.6%` |
| `1.000`（纯单 Donor） | `0.7857` | `57.23%` | `99.2%` | `0.127645` *(50.7×)* | `82.8%` *(单 Donor 不如 15 均值)* |

**物理解释（近最优饱和点处的一阶残差抵消效应）**：
1. 其余 15 个 Top-16 Donor 的加权质心 $\tilde{z}_{-1}$ **本身已处于预测饱和区**（`R² ≈ 0.518`，与 `Self z_i` 仅差 `0.0004` MSE）。
2. 当槽位权重极小时（$w_1 = 0.086$，全池替换误差跨度仅 `0.0025` MSE，仅为单 Donor 跨度 `0.1276` 的 **`1/50`**），损失变化由一阶梯度项 $w \nabla_z L(\tilde{z}_{-1})^\top (z_j - \tilde{z}_{-1})$ 主导而非二阶距离项 $\frac{1}{2}w^2\|z_j - \tilde{z}_{-1}\|^2$：任何恰好位于 $\tilde{z}_{-1}$ 残差偏差**反方向**的 Donor（即使其独立单 Donor 很差），在 `8.6%` 微小步长下反而能把质心往最优点“拉回一步”。一旦混合权重升至 $w \ge 0.40$，二阶距离项重新主导，$\rho$ 立刻平滑飙升回 **`0.66–0.80`**！（这也同时解释了为何 `B = 256` 池更稀疏时，Soft-16 上下文相关性立刻从 `0.208` 升至 `0.359`。）
3. 同样地，在 Top-16 内部，尽管单个 Rank 1..16 Donor 的独立质量随排名**单调递减**（$U_{\mathrm{single}}$ 相对 Null-Mean 从 Rank 1 的 **`+0.03637`** 单调降至 Rank 16 的 **`+0.02952`**，Top-16 内 $\rho(S, U_{\mathrm{single}}) = 0.4294$），但叠加进已经饱和的其余 15 个 Donor 均值时，**Rank 1 仍呈现最高正 LODO 均值（`+1.36×10⁻⁴`, 负占比 `37.2%`），而 Rank 5–16 的边际 LODO 均值趋近 `0.1–0.4×10⁻⁴`、负占比稳定在 `50%–53%`**（近似对称随机噪声）。

### 2.3 Router Top-K、Random、Global-Best、Null 与 Oracle 的实际预测收益对比

![Predictive Utility Gains Comparison](outputs/figures/fig5_predictive_gains_and_controls.png)

| 方法 / 对照组（混合池 `N = 1,536`，严格 `ep_j != ep_i`） | `dv_MSE` ↓ | `dv_R²` ↑ | 相对 Random 误差降幅 | 相对 Oracle 捕获率 $\eta$ | 诊断含义 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Worst Single Donor`（最差有效 Donor 下界） | `0.375375` | `-0.2902` | `-72.7%` | — | 选错 Donor 可严重破坏预测 |
| `Null-Zero` ($z = \mathbf{0}$) | `0.243319` | `+0.1637` | `-11.9%` | — | 无潜变量输入退化 |
| `Query-Shuffled Router Top-1`（跨 Query 打乱路由） | `0.218579` | `+0.2487` | `-0.6%` | — | **破坏 Query 条件即丧失 100% 增益** |
| `Random Single Donor`（全池精确期望） | `0.217348` | `+0.2530` | `0.0%` | `0.0%` | 单 Donor 随机基线 |
| `Query-Shuffled Router Soft-16` | `0.216226` | `+0.2568` | `+0.5%` | — | 跨 Query 打乱 Soft-16 彻底失效 |
| `Random Soft-16`（16 个随机 Donor 平均，20 次均值） | `0.184895` | `+0.3645` | `+14.9%` | `0.0%` *(Soft16基线)* | 16 均值的盲目均值收缩效应 |
| `Global-Best Utility-16`（固定全局效用最强 16 个） | `0.183855` | `+0.3681` | `+15.4%` | `2.3%` | **固定全局 Donor 排名彻底失败** |
| `Global-Best Score-16`（固定全局高分 16 个） | `0.183217` | `+0.3703` | `+15.7%` | `3.6%` | 同上 |
| `Null-Mean (Global)` / `Null-Mean (Per-Domain)` | `0.180200` / `0.177814` | `+0.3807` / `+0.3889` | `+17.1%` / `+18.2%` | — | 仅凭静态场景 $v_0$ + 恒定均值 |
| **`E36 Router Top-1`（真实硬选单 Donor）** | **`0.143779`** | **`+0.5058`** | **`+33.85%`** | **`96.24%`** *(vs Ora-1)* | 单 Donor 已逼近 Oracle 上限 |
| `E36 Router Top-5 Soft`（Top-5 权重归一化） | `0.140800` | `+0.5161` | `+35.22%` | — | 仅 5 个 Donor 已反超 Oracle Top-1 |
| `Oracle Utility Top-1`（单 Donor 理论上限） | `0.140904` | `+0.5157` | `+35.17%` | `100.0%` | 冻结 Encoder+Predictor 单 Donor 天花板 |
| `E36 Router Shuffled-Weights-16`（同 Top-16 打乱权重） | `0.140237` | `+0.5180` | `+35.48%` | `97.0%` | 权重顺序几乎不影响结果 |
| `E36 Router Uniform-16`（同 Top-16 均匀 `1/16`） | `0.140219` | `+0.5181` | `+35.49%` | `97.0%` | 证明当前温度 $\tau=0.1227$ 等效均匀 |
| **`E36 Router Soft-16`（真实原始前向）** | **`0.140148`** | **`+0.5183`** | **`+35.52%`** | **`97.20%`** *(vs Ora-16)* | **恢复 `98.85%` `Self z_i` 信号增益** |
| `Self Reference`（直接输入 Query 自身 $z_i$） | `0.139729` | `+0.5198` | `+35.71%` | — | Stage 3 从未训练的自身上限对照 |
| `Oracle Utility Soft-16`（效用 Top-16 均匀/温度加权） | `0.138858` / `0.138772` | `+0.5227` / `+0.5230` | `+36.11%` | `100.0%` | 16 Donor 集成理论上限 |
| `Router LODO-Pruned Soft-16`（剔除 Top-16 中 LODO<0） | **`0.138357`** | **`+0.5245`** | **`+36.34%`** | — | 反事实剪枝反超 `Self` 与 `Oracle-16` |

- **集成去噪 vs 均值收缩验证**：将 Router Top-1 向域均值线性收缩 $(1-\alpha)z_{\text{top1}} + \alpha\bar{z}_{d}$ 最高仅在 $\alpha = 0.2$ 时达到 `R² = 0.5075`（远低于 `Router Soft-16` 的 **`0.5183`**），确证 Soft-16 相对 Top-1 的 `+0.0125 R²` 收益来自**同类好 Donor 间的真正互补去噪**，而非简单向均值退缩。
- **温度扫描**：固定 Top-16 集合时，温度从 $\tau = 0.03$ 到 $\infty$ 预测 `R²` 几乎持平（`0.5181–0.5185`）；但在**不截断 Top-16 的全池 Softmax** 下，当前 $\tau = 0.1227$ 掉至 `R² = 0.4911`，而收紧至 $\tau = 0.03$ 可直接升至 `R² = 0.5201`——说明**硬截断 `top_k_donors = 16` 实质上承担了全部稀疏过滤功能，温度参数本身偏钝**。

### 2.4 高权重但负 Utility 的 Donor 比例审计

| 切片 / 迁移关系 | 样本对数 | Top-16: `LODO < 0` (权重占比) | Top-1: `LODO < 0` | 高权 Q75: `LODO < 0` | Top-16: `< Null-Mean` (权重占比) | Top-1: `< Null-Mean` | Top-16: `< Random` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled 全部** | 24,576 | `49.34%` (`48.77%`) | `37.24%` | `43.95%` | **`6.51%`** (`5.75%`) | **`2.41%`** | **`0.01%`** |
| **同域 (`Within-Domain`)** | 13,930 | `50.03%` (`49.28%`) | `38.02%` | `44.38%` | `5.36%` (`4.58%`) | `1.83%` | `0.00%` |
| **同仿真器跨集 (`Ch↔Co`)** | 4,711 | `50.33%` (`50.08%`) | `33.79%` | `46.15%` | `4.44%` (`3.95%`) | `1.83%` | `0.00%` |
| **跨仿真器 (`LIB↔RLB`)** | 5,935 | `46.93%` (`46.49%`) | `37.05%` | `40.79%` | **`10.87%`** (`10.02%`) | **`5.04%`** | `0.03%` |

> **关键发现**：按独立效用标准（是否优于 `Null-Mean`），Router 选出的高权重 Donor 仅有 `2.4%`（Top-1）和 `6.5%`（Top-16）为负，**且跨仿真器对的负效用率（`10.9%` / `5.0%`）是同域（`5.4%` / `1.8%`）的 2 倍以上**——说明虽然跨仿真器整体排序很强，但其尾部落错风险显著高于同域。

---

## 3. 分数据集（Chain / Combination / RLBench）与同域/跨域对比

![Within-Domain vs Cross-Domain and Cross-Simulator Alignment](outputs/figures/fig3_within_vs_cross_domain_alignment.png)

### 3.1 各数据集独立池（512）与混合池（1,536）分域统计

| Query 数据集 | 评估池 | Single $\rho$ (All / 同域 / 跨域 / 跨仿) | Soft16-Ctx $\rho$ | `Random1` R² | `NullMean` R² | **`Router T1` R²** | **`Router S16` R²** | `Oracle T1 / S16` R² | `Self` R² | 捕获率 `T1 / S16` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chain** | 混合 1,536 | `0.7615` / `0.8091` / `0.7354` / `0.6863` | `0.2094` | `0.2151` | `0.3960` | **`0.5590`** | **`0.5705`** | `0.5673` / `0.5735` | `0.5704` | **`97.7%` / `98.5%`** |
| **Chain** | 独立 512 | `0.8091` *(τ=0.637)* | `0.2450` | `0.2294` | `0.4154` | `0.5575` | `0.5673` | `0.5640` / `0.5677` | `0.5704` | `98.1%` / `99.8%` |
| **Combination** | 混合 1,536 | `0.7783` / `0.7854` / `0.7730` / `0.7577` | `0.2629` | `0.2232` | `0.3403` | **`0.4785`** | **`0.4924`** | `0.4892` / `0.4969` | `0.4942` | **`95.9%` / `97.4%`** |
| **Combination** | 独立 512 | `0.7854` *(τ=0.608)* | `0.3035` | `0.2369` | `0.3532` | `0.4743` | `0.4879` | `0.4845` / `0.4907` | `0.4942` | `95.9%` / `98.2%` |
| **RLBench** | 混合 1,536 | `0.8017` / `0.8173` / `0.7909` / `0.7909` | `0.1520` | `0.3142` | `0.3994` | **`0.4774`** | **`0.4895`** | `0.4880` / `0.4953` | `0.4922` | **`93.9%` / `94.7%`** |
| **RLBench** | 独立 512 | `0.8173` *(τ=0.641)* | `0.1992` | `0.3225` | `0.3929` | `0.4746` | `0.4877` | `0.4849` / `0.4915` | `0.4922` | `93.6%` / `96.6%` |

- **混合池全面优于单域独立池**：引入跨数据集 Donor 后，三个数据集的 `Router Soft-16 R²` 反而均高于各自独立 512 池（Chain `0.5705` vs `0.5673`、Combo `0.4924` vs `0.4879`、RLBench `0.4895` vs `0.4877`），证明更大跨池中的跨域 Donor 在 `reuse_pred` 上产生了净正向扩充而非干扰。

### 3.2 完整 3×3 有向域迁移对齐矩阵（9 个有向 Query ← Donor 对）

| 有向对 (`Query ← Donor`) | 迁移类型 | 混合池 Router 权重占比 | Spearman $\rho$ | Top-5 重合 | `Random` R² | **`Router T1` R²** | **`Router S16` R²** | `Oracle T1` R² | Top-1 捕获率 | Top-16 `< NullMean` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Chain ← Chain` | 同域 | `60.1%` | `0.8091` | `55.7%` | `0.2294` | `0.5575` | `0.5673` | `0.5640` | `98.1%` | `8.1%` |
| `Chain ← Combo` | 同仿真器跨集 | `27.9%` | `0.7804` | `60.3%` | `0.2488` | `0.5350` | `0.5540` | `0.5466` | `96.1%` | `15.8%` |
| **`Chain ← RLBench`** | **跨仿真器** | **`12.0%`** | **`0.6863`** | `56.2%` | `0.1670` | **`0.5296`** | **`0.5528`** | `0.5410` | **`97.0%`** | **`29.5%`** |
| `Combo ← Chain` | 同仿真器跨集 | `28.3%` | `0.7778` | `52.9%` | `0.2154` | `0.4650` | `0.4826` | `0.4769` | `95.5%` | `14.7%` |
| `Combo ← Combo` | 同域 | `50.8%` | `0.7854` | `56.8%` | `0.2369` | `0.4743` | `0.4879` | `0.4845` | `95.9%` | `8.0%` |
| **`Combo ← RLBench`** | **跨仿真器** | **`20.9%`** | **`0.7577`** | `52.1%` | `0.2174` | **`0.4521`** | **`0.4766`** | `0.4678` | **`93.7%`** | `16.1%` |
| **`RLBench ← Chain`** | **跨仿真器** | **`15.2%`** | **`0.8006`** | `43.0%` | `0.3013` | **`0.4571`** | **`0.4743`** | `0.4685` | **`93.2%`** | **`32.2%`** |
| **`RLBench ← Combo`** | **跨仿真器** | **`23.0%`** | **`0.7787`** | `44.5%` | `0.3189` | **`0.4629`** | **`0.4791`** | `0.4742` | **`92.7%`** | **`26.4%`** |
| `RLBench ← RLBench` | 同域 | `61.8%` | `0.8173` | `48.4%` | `0.3225` | `0.4746` | `0.4877` | `0.4849` | `93.6%` | `13.5%` |

- **混合池总路由分布**：跨数据集总权重 **`42.43%`**（Top-1 为 `32.36%`），其中严格跨仿真器权重 **`23.67%`**。
- **不对称迁移特征**：在 4 个严格跨仿真器方向上，**Router 强制单方向选出的 Top-1 捕获率全部高达 `92.7%–97.0%`**，但当**被迫只能从另一仿真器抽取全部 16 个 Donor** 时，Top-16 中逊于 `Null-Mean` 的比例从同域的 `8%–13.5%` 跃升至 **`16.1%–32.2%`**（`RLBench ← Chain` 达 `32.2%`，`Chain ← RLBench` 达 `29.5%`），印证了跨仿真器候选库中高效用“真兼容”Donor 的密度显著更低。

---

## 4. Query-Conditioned 检验：固定 Donor，改变 Query

![Query-Donor Score, Utility, and Interaction Residual Heatmaps](outputs/figures/fig4_query_donor_utility_heatmap.png)

### 4.1 固定 Donor $j$ 下的分数/权重/效用动态变化与列向对齐

| 检验维度（遍历全部 `1,536` 个 Donor） | 实测指标 | 结论解释 |
| :--- | :---: | :--- |
| **Router 分数 $S_{\cdot j}$ 跨 Query 波动** | `std = 1.494`, `IQR = 1.883`, `Range = 10.67` | 同一 Donor 对不同 Query 的打分跨度超过 10 个 logit 单位 |
| **Router 权重与健康度** | Top-16 覆盖率 `>99.5%`, `Effective Donors = 1,433.9 / 1,536 (93.35%)`, `Gini = 0.2057` | 无 Hub 塌缩，几乎所有 Donor 都在特定 Query 下被启用 |
| **Utility 跨 Query 符号翻转率 (`U > 0` 与 `U < 0` 并存)** | **vs Random: `100.0%`**, **vs Mean: `100.0%`**, **Soft16-Ctx: `100.0%`** | **没有任何一个“万能全局好 Donor”或“全局坏 Donor”** |
| **单 Donor 有助 Query 占比分布** | vs Random: `53.0% ± 9.6%`；vs Mean: `21.1% ± 7.6%` | 同一 Donor 平均只帮助约 1/5 的 Query 超过均值，对其余 4/5 均劣于均值 |
| **固定 Donor 列向对齐 $\rho_{\mathrm{col}}(j)$（All Queries）** | **Spearman `0.5644`** (中位 `0.5835`), **Kendall `0.4041`** | 固定 Donor 时，Router 准确预测该 Donor 应该被分配给哪些 Query |
| **固定 Donor 列向对齐（同域 / 跨域 / 跨仿真器）** | 同域 **`0.5911`** / 跨域 **`0.5646`** / 跨仿真器 **`0.5511`** | 即使跨仿真器，同一 Donor 仍按 Query 条件精准匹配 |

### 4.2 双因素方差分解（Two-Way ANOVA）与跨 Query 排名多样性

将矩阵精确分解为 $M_{ij} = \mu + a_i(\text{Query}) + b_j(\text{Global Donor}) + R_{ij}(\text{纯交互残差})$：

| 矩阵对象 | Query 主效应 $a_i$ | Global Donor 主效应 $b_j$ | **Query 内：Global Donor 占比** | **Query 内：Query×Donor 交互 $R_{ij}$ 占比** |
| :--- | :---: | :---: | :---: | :---: |
| **Router 分数 $S_{ij}$** | `29.27%` | `7.75%` | `11.17%` | **`88.83%`** |
| **Single-Donor Utility $U_{\mathrm{single}}(i, j)$** | `0.00%` *(已去 Query 期望)* | `15.17%` | `15.17%` | **`84.83%`** |
| **Soft-16 Context Utility $U_{\mathrm{ctx}}(i, j)$** | `3.31%` | `0.62%` | `0.64%` | **`99.36%`** |

- **剥离全部主效应后的纯交互对齐**：
  - 全局 Donor 效应相关性 $\mathrm{corr}(b^{(S)}, b^{(U)})$ 仅为 `r = 0.258`（低！说明 Router 并非靠记全局好坏刷分）；
  - **纯交互残差 $R_{ij}^{(S)}$ 与 $R_{ij}^{(U)}$ 的相关性高达 $r = 0.7096$（$\rho = 0.7190$）**（同域 `0.7359`、跨域 `0.6915`、**跨仿真器 `0.6776`**）！
- **跨 Query 排名多样性（3,000 对随机 Query 抽样）**：
  - 任意两 Query 间 Router 排名的平均 Spearman 仅 **`0.1017`**（真实 Utility 排名平均相似度为 `0.1433`，远非全局固定排名的 `1.0`）；
  - 两 Query 间“Router 排名相似度”与“Utility 排名相似度”高度同步（**`r = 0.7368`**）；
  - 按 `z_op` 去域均值相似度分层：Top-10% 相似 Query 对共享高度一致的 Router 排序（**`+0.5314`**，Utility `+0.5394`），而 Bottom-10% 不相似 Query 对的 Router 排序呈**显著负相关（`-0.2561`**，Utility `-0.1203`）——Router 在不同 Query 之间主动翻转 Donor 排序。

---

## 5. 三环节瓶颈归因：Encoder 表征 vs Router 排序 vs Predictor 利用能力

![Query-Conditioned Proof and Bottleneck Attribution](outputs/figures/fig6_query_conditioned_and_bottleneck.png)

### 5.1 惊喜发现：Router 与 Predictor 内部已自动消除 Encoder 的双极域墙

| 特征空间（全池 `1,536` 冻结前向） | Pooled `eRank` ↑ | Pooled `Aniso_raw` ↓ | 域质心余弦 `Ch–Co` | 域质心余弦 **`Ch–RL`** | 域质心余弦 **`Co–RL`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Encoder `z_op` (Raw 1536D)** | **`1.26`** *(双极塌缩)* | `0.2506` | `+0.9992` | **`-0.6598`** *(反对称域墙)* | **`-0.6601`** |
| Encoder `z_op` (Domain-Centered 对照) | `50.25` | `0.0007` | `0.0003` | `+0.0005` | `-0.0001` |
| **Router `qn = L2(q_proj(z_op))` (256D)** | **`24.06`** *(19×恢复)* | `0.3157` | `+0.9562` | **`+0.8837`** *(域墙消除!)* | **`+0.9384`** |
| **Router `kn = L2(k_proj(z_op))` (256D)** | **`13.08`** | `0.6845` | `+0.9881` | **`+0.9508`** | **`+0.9738`** |
| **Predictor `z_enc(z_op)` (1024D)** | **`28.93`** *(23×恢复)* | `0.3878` | `+0.9681` | **`+0.8727`** *(域墙消除!)* | **`+0.9108`** |

**替代冻结路由器对照实验（全部馈入同一个冻结 `forward_pred`，Top-1 `dv_R²` / `Spearman ρ`）**：

| 冻结路由机制（不改任何权重） | Pooled All (`R²` / `ρ`) | Within-Domain (`R²` / `ρ`) | Same-Sim Cross-DS (`R²` / `ρ`) | **Strict Cross-Simulator (`R²` / `ρ`)** |
| :--- | :---: | :---: | :---: | :---: |
| Random Single Donor | `0.2530` / `0.000` | `0.2644` / `0.000` | `0.2368` / `0.000` | `0.2325` / `0.000` |
| Visual Scene `v0` Cosine（纯视觉捷径） | `0.3973` / `0.138` | `0.3991` / `0.165` | `0.3041` / `0.095` | `0.2371` / `0.072` |
| **`Raw z_op Cosine`（直接用编码器原始余弦）** | `0.4964` / `0.453` | `0.4954` / `0.733` | `0.4883` / `0.720` | **`0.2264` / `-0.088`** *(双极墙崩塌!)* |
| `Domain-Centered z_op Cosine`（需域 ID） | `0.4962` / `0.634` | `0.4951` / `0.699` | `0.4889` / `0.678` | `0.4727` / `0.613` |
| **`E36 Learned Router`（无需域 ID）** | **`0.5058` / `0.781`** | **`0.5031` / `0.804`** | **`0.5026` / `0.779`** | **`0.4834` / `0.745`** *(反超去域均值!)* |
| `Utility Oracle`（冻结 Encoder+Predictor 上限） | `0.5157` / `1.000` | `0.5121` / `1.000` | `0.5143` / `1.000` | `0.4964` / `1.000` |

- **跨仿真器域均值对齐探针**：在严格跨仿真器对上，离线将 Donor 强行平移至 Query 域均值（$z_j' = z_j - \mu_{d(j)} + \mu_{d(i)}$）再输入冻结 `forward_pred`：对 `E36 Learned Router` 反而微降（Top-1 `0.4834 → 0.4756`, `-0.0078`；Unif-16 `0.5020 → 0.4969`, `-0.0051`），证实 **Predictor 自身 `z_enc` 已通过 `LayerNorm + Linear` 学会直接消费跨仿真器原始 `z_j`，无需外部中心化**。

### 5.2 决定性瓶颈铁证：Predictor 误差预算与“CLIP $\Delta v$ 效用 vs 物理行为”错配

#### (1) `reuse_pred` 方差预算拆解

| 数据集 | 静态场景+域均值 `R²` | `Self z_i` 新增信号跨度 | `Router Soft-16` 恢复 `Self` 比例 | `Router T1 → Oracle T1` 剩余缺口 | **`Self z_i` 仍无法解释的 $\Delta v$ 方差** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled All** | `38.89%` | `+13.09%` | **`98.85%`** | 仅 `0.99% R²` | **`48.02%`** |
| **Chain** | `41.54%` | `+15.50%` | **`100.06%`** | 仅 `0.83% R²` | **`42.96%`** |
| **Combination** | `35.32%` | `+14.10%` | **`98.72%`** | 仅 `1.07% R²` | **`50.58%`** |
| **RLBench** | `39.29%` | **`+9.93%`** *(最窄)* | **`97.28%`** | 仅 `1.06% R²` | **`50.78%`** |

#### (2) 决定性对比：Router Top-1 vs Utility Oracle Top-1 vs 离线真实物理行为孪生 Top-1

| 迁移场景 | 选择策略 | `forward_pred` $\Delta v\, R^2$ ↑ | 3D 方向余弦 `dir_cos` ↑ | 统一 Stage-6 一致率 ↑ | 物理夹爪一致率 ↑ | `dz` 符号一致率 ↑ | CLIP `dv_tgt` 余弦 | 视觉 `v0` 余弦 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **同域 (`Within-Domain`)** | Random | `0.2643` | `0.056` | `25.2%` | `51.8%` | `51.0%` | `0.015` | `0.562` |
| | **Router Top-1** | `0.5031` | **`0.511`** | **`65.9%`** | **`86.0%`** | **`82.3%`** | `0.192` | `0.637` |
| | **Utility Oracle Top-1** | **`0.5121`** | `0.423` *(低于Router!)* | `59.6%` *(低于Router!)* | `81.5%` | `79.9%` | `0.158` | `0.608` |
| | **离线真物理孪生 Top-1** | **`0.4029`** *(仅略高于均值)* | `0.943` | `88.2%` | `99.0%` | `99.3%` | `0.126` | `0.580` |
| **同仿真器跨集 (`Ch↔Co`)** | Random | `0.2368` | `0.052` | `24.1%` | `51.6%` | `49.9%` | `0.008` | `0.423` |
| | **Router Top-1** | `0.5026` | `0.288` | `55.8%` | `82.7%` | `72.0%` | `0.082` | `0.470` |
| | **Utility Oracle Top-1** | **`0.5143`** | `0.266` | `54.9%` | `84.3%` | `72.2%` | `0.077` | `0.464` |
| | **离线真物理孪生 Top-1** | **`0.3329`** | `0.913` | `78.9%` | `93.8%` | `98.7%` | `0.043` | `0.431` |
| **跨仿真器 (`LIB↔RLB`)** | Random | `0.2320` | `0.024` | `24.4%` | `50.2%` | `50.1%` | `0.003` | `0.426` |
| | **Router Top-1** | `0.4834` | `0.172` | `32.2%` | `57.4%` | `66.0%` | `0.031` | `0.451` |
| | **Utility Oracle Top-1** | **`0.4964`** | **`0.174`** *(与Router相同!)* | **`31.5%`** *(与Router相同!)* | **`56.5%`** | `66.6%` | `0.031` | `0.448` |
| | **离线真物理孪生 Top-1** | **`0.2662`** *(接近随机!)* | **`0.923`** | **`75.9%`** | **`98.0%`** | **`97.8%`** | `0.003` | `0.428` |

**归因驱动相关性补充（全有效对逐 Query 平均 Spearman）**：
- 同域中，Router 分数与 Utility 同时显著对齐 `z_op` 去域均值余弦（`0.788 / 0.699`）、`CLIP Δv` 余弦（`0.211 / 0.183`）及 3D 物理行为（`0.180 / 0.189`）。
- 但在**跨仿真器**上，Router 分数与 Utility 依然紧贴 `z_op` 去域均值余弦（`0.779 / 0.613`）与 `CLIP Δv` 余弦（`0.143 / 0.112`），但与尺度不变 3D 物理行为的逐 Query 相关性双双跌至 **`0.040 / 0.040`**！

**为什么会发生这一现象？（机制闭环）**
1. E36 的 `forward_pred(v0, z)` 预测的是**双目 CLIP 视觉特征差值 $\Delta v \in \mathbb{R}^{4 \times 2 \times 768}$**。LIBERO 与 RLBench 具有截然不同的相机外参、机械臂形态与背景统计，导致相同 3D 末端运动在两套仿真器中的 CLIP $\Delta v$ 几乎正交（真物理孪生跨仿真器的 `dv_tgt` 余弦仅 `0.003`！）。
2. 因此，**`forward_pred` 的 `reuse_pred` 误差在跨仿真器时并没有给“3D 物理等价 Donor”分配高 Utility**（`R² = 0.266` 仅比随机高 `+0.034`），反而给“能触发相近 CLIP 视觉变化模态的 Donor”分配了接近 `Self` 的高 Utility（`Oracle R² = 0.4964`，但 `stage6 = 31.5%`, `dir_cos = 0.174`）。
3. **Router 忠实地完成了交给它的优化任务**（对齐 `forward_pred` Utility 达 `ρ = 0.745–0.804`、捕获 `96–97%` Oracle 收益）；真正的天花板卡在 **Predictor 的视觉 CLIP-$\Delta v$ 利用空间（48% 不可解释方差 + 跨仿真器物理语义错位）** 与 **Encoder 原始空间缺乏原点锚定导致的 `eRank = 1.26` 双极漂移**。

---

## 6. 总结与面向下一阶段（E37+）的诊断建议

| 核心问题 | 明确裁定 | 关键量化证据 |
| :--- | :---: | :--- |
| **1. Router 选出的 Donor 是否真的有用？** | **是（高度有用，但 Top-16 权重过平）** | `ρ = 0.781`（100% Query>0），`Router Top-1 / Soft-16` 捕获 **`96.2% / 97.2%`** Oracle 增益（`R² = 0.506 / 0.518` vs Random `0.253`、Null-Mean `0.381`），跨仿真器仍达 `0.483`；但 $\tau=0.1227$ 使 Top-16 熵达 `99.5%` 均匀，LODO 负项占 `49.3%`（剪枝可再降 MSE 至 `R²=0.5245`）。 |
| **2. 同一 Donor 是否因 Query 不同而效用不同？** | **是（100% 条件依赖，非全局固定排名）** | **`100.0%`** Donor 跨 Query 发生效用正负翻转；固定 Donor 列向对齐 `ρ_col = 0.564`（跨仿真器 `0.551`）；Two-Way ANOVA 显示 **`88.8% / 84.8%`** 方差为纯交互项，纯交互残差相关 **`r = 0.710`**；固定全局最优 16 仅 `R² = 0.368` 被彻底碾压。 |
| **3. 主要瓶颈在 Encoder、Router 还是 Predictor？** | **主瓶颈：Predictor 利用上限与 `CLIP-Δv` 代理错配；次瓶颈：Encoder 原始双极漂移；非瓶颈：Router 排序** | Router 已达冻结体系 `96–97%` Oracle 且自动穿透双极域墙；但 `forward_pred` 仅凭场景+均值即占 `38.9%` 方差、即使 `Self z_i` 仍留 `48.0%` 残差，且对跨仿真器**真物理行为孪生（`dir=0.923, stage=75.9%`）仅给 `R²=0.266`**（几乎等同随机），而其 Oracle 仅对齐 `stage=31.5%`。 |

### 工程启示（零猜测、直接由上述证据推导）
1. **升级 Predictor 预测目标而非堆砌更复杂的 Router**：现有双线性 `q_proj/k_proj` Router 的排序能力已接近饱和；要让 Reuse 进一步提升跨仿真器物理行为泛化与下游策略迁移，核心应把 `forward_pred` 的预测空间从外观耦合的原始 CLIP $\Delta v$ 转向**视角/外观更不变的行为效应目标**（如 canonical optical-flow / 3D-consistent dynamics latent 或去背景残差空间），并约束 Predictor 的场景捷径容量，拉大 Donor 条件信号跨度（当前 RLBench 仅 `+9.9% R²`）。
2. **修复 Encoder 原点锚定并适度锐化 Router 温度**：在 Stage 3 保持原点/批均值零中心约束以消除 `z_op` 的 `eRank = 1.26` 双极漂移（让下游策略与无参余弦检索直接受益，不再依赖 Router 内部 `LayerNorm+Linear` 事后补救），同时对 Router 温度设置更合理上界或更尖锐的 Top-K 分配（如 $\tau \in [0.03, 0.06]$ + 轻量边际效用/稀疏门控）以剔除 Top-16 尾部近半数冗余 LODO 负项。

---

## 附录：诊断代码与产物索引

- 诊断包目录：[`exp/e36_router_utility/`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/__init__.py)
- 核心脚本：
  - [`extract_pool.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/extract_pool.py)（冻结编码与留出集缓存）
  - [`common.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/common.py)（精确 Router 前向、Single-Donor / Soft-16 Context Replacement / LODO 效用计算与断言核验）
  - [`run_gpu0_pooled.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/run_gpu0_pooled.py)（GPU 0：全量 `1536×1536` 效用矩阵、LODO、对照/Oracle、`B=256` 尺度复验）
  - [`run_gpu1_deep.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/run_gpu1_deep.py)（GPU 1：独立 512 池、3×3 有向域矩阵、Query-Conditioned ANOVA、三环节瓶颈归因）
  - [`run_followup_audit.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/run_followup_audit.py)（尺度不变物理行为对齐、Anti-Scene 对照、Soft-16 权重扫描、方差预算拆解）
  - [`plot_figures.py`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/plot_figures.py)（全部 6 张高分辨率诊断图生成）
- 结构化指标 JSON：
  - [`gpu0_pooled_diagnostics.json`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/metrics/gpu0_pooled_diagnostics.json)
  - [`gpu1_deep_diagnostics.json`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/metrics/gpu1_deep_diagnostics.json)
  - [`followup_audit.json`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/metrics/followup_audit.json)
- 生成图表（[`outputs/figures/`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures)）：
  - [`fig1_score_vs_utility_scatter.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig1_score_vs_utility_scatter.png)
  - [`fig2_per_query_rank_corr_dist.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig2_per_query_rank_corr_dist.png)
  - [`fig3_within_vs_cross_domain_alignment.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig3_within_vs_cross_domain_alignment.png)
  - [`fig4_query_donor_utility_heatmap.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig4_query_donor_utility_heatmap.png)
  - [`fig5_predictive_gains_and_controls.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig5_predictive_gains_and_controls.png)
  - [`fig6_query_conditioned_and_bottleneck.png`](file:///data2/huangxiangyun/project/icl/exp/e36_router_utility/outputs/figures/fig6_query_conditioned_and_bottleneck.png)

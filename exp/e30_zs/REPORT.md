# E30-ZS — Strict Zero-Shot Chain-to-Combination Transfer

> **核心协议与早停说明**：严格冻结 E29 已训练的配对完整系统（`Chain A_base Encoder + Chain A Policy` vs `Chain B_reuse Encoder + Chain B Policy`），**零重新训练、零微调、零统计量/归一化重拟合、零权重交叉交换**，直接以官方 Combination 测试 Demo 作为推理时 ICL Context，在 LIBERO-Gen Spatial Combination 的 10 个未见 Pick-Place 组合任务上开展严格零样本闭环评测。在完成 **3,800 局 E29 配对实测**（`default`: seeds [42, 101] (2000 trials), `shifted`: seeds [42] (1000 trials), `counterfactual`: seeds [42] (400 trials), `no_demo`: seeds [42] (400 trials)）及 **1,000 局 100%-Chain 参考评测**（合计 **4,800 局**）后，因所有严格零样本 SR 均处于极低地面区间（`0.40%–1.40%`，100%-Chain 参考亦仅 `4.00%`），按用户指示提前终止剩余 Seed 评测并归档全部已测结果。

## 0. Checkpoint、零泄漏与参数不可变性审计

- **严格配对检查**：全部 6 组 E29 Chain 系统均通过 [audit_zs.py](file:///data2/huangxiangyun/project/icl/exp/e30_zs/audit_zs.py) 强断言校验——每组策略仅绑定自身配对编码器（零跨条件交换），`use_compat=False`、`uses_u95_actions=False`，训练数据严格限定于 LIBERO Goal Chain `S5`（700 条轨迹），0 条 Combination 数据参与训练或统计。
- **保留原始 Chain 归一化与统计量**：全部 6 组系统均保留原始 Goal Chain `ActionNormalizer`（`scale=[1.06667, 1.06667, 1.06667, 1, ...]`, `offset=0`）与原始 Chain `z_mean / latent_std_s_c`，推理期全程 `eval() + inference_mode()`，经 [verify_immutability.py](file:///data2/huangxiangyun/project/icl/exp/e30_zs/verify_immutability.py) 实测推理前后 `visual / encoder / policy` `state_dict` SHA-256 哈希完全一致（重复推理最大差异 `0.00e+00`，**0 比特参数或状态变化**）。
- **复用 100%-Chain 零样本参考**：直接复用 E30 已完成的 100%-Chain（13,995 轨迹）零样本 Combination 500 局日志：`BPP_Scratch`（Chain 81.48% SR）为 **`20/500 = 4.00%`**，`X_Res_Vis + E19 G2`（Chain 79.56% SR）同样为 **`20/500 = 4.00%`**。

## 1. 严格零样本闭环总览（已完成 3,800 局配对 MuJoCo 实测）

![E30-ZS Overview and Failures](outputs/figures/fig1_zs_overview_and_failures.png)

### 1.1 主对照表（`ΔSR_ZS = SR(B_reuse) − SR(A_base)`）

| 协议 | 已测 Seeds | Trials/Seed | A: Chain Base SR (%) | B: Chain Reuse SR (%) | Macro SR (B vs A) | 逐 Seed ΔSR | Pooled ΔSR_ZS [95% CI] | W/L/T | McNemar p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `default` | 42,101 | 500 | `0.70 ± 0.10` | `0.90 ± 0.50` | `0.90` vs `0.70` | `s42:+0.80` / `s101:-0.40` | **`+0.20` `[-0.60, +1.00]`** | 9/7/984 | `8.036e-01` |
| `shifted` | 42 | 500 | `1.00 ± 0.00` | `0.80 ± 0.00` | `0.80` vs `1.00` | `s42:-0.20` | **`-0.20` `[-1.00, +0.60]`** | 2/3/495 | `1.000e+00` |
| `counterfactual` | 42 | 200 | `0.50 ± 0.00` | `1.00 ± 0.00` | `1.00` vs `0.50` | `s42:+0.50` | **`+0.50` `[-1.00, +2.00]`** | 2/1/197 | `1.000e+00` |
| `no_demo` | 42 | 200 | `0.00 ± 0.00` | `0.00 ± 0.00` | `0.00` vs `0.00` | `s42:+0.00` | **`+0.00` `[+0.00, +0.00]`** | 0/0/200 | `1.000e+00` |
| **`default + shifted` (Pooled 1,500)** | all completed | — | `0.80` | **`0.87`** | — | — | **`+0.07` `[-0.53, +0.67]`** | 11/10/1479 | **`1.000e+00`** |

### 1.2 与 100%-Chain 零样本参考及 E30 5%-Combination 独立策略对照（Default）

| 系统 | 目标域训练数据 | 源域动作监督 | Combination Default SR (%) | Never Grasped (%) | Wrong Bowl (%) | Grasped Wrong Place/Drop (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E30-ZS: Chain `A_base` (2-Seed, 1000 trials)** | **0%** (Zero-Shot) | 5% Chain S5 (700) | `0.70 ± 0.10` | `67.8%` | `17.5%` | `14.0%` |
| **E30-ZS: Chain `B_reuse` (2-Seed, 1000 trials)** | **0%** (Zero-Shot) | 5% Chain S5 (700) | `0.90 ± 0.50` | `63.9%` | `16.5%` | `18.7%` |
| Ref: 100%-Chain `BPP-Scratch` (Chain 81.48%) | **0%** (Zero-Shot) | 100% Chain (13,995) | `4.00` | `47.6%` | `26.6%` | `21.8%` |
| Ref: 100%-Chain `X_Res_Vis + E19 G2` (Chain 79.56%) | **0%** (Zero-Shot) | 100% Chain (13,995) | `4.00` | `59.8%` | `17.2%` | `19.0%` |
| E30 Ref: 独立 5%-Combo `A_base` Policy (3-Seed) | 5% Combo (369) | — | `30.67 ± 2.36` | `8.9%` | `1.1%` | `59.3%` |
| E30 Ref: 独立 5%-Combo `B_reuse` Policy (3-Seed) | 5% Combo (369) | — | **`33.33 ± 2.21`** | `5.4%` | `0.5%` | `60.8%` |

## 2. 逐任务、跨物体类别与失败模式深度分解

![Per-Task and Regimes](outputs/figures/fig2_zs_per_task_and_regimes.png)

### 2.1 跨物体/跨布局类别零样本 SR（Default 2-Seed Pooled, 1000 trials）

| 类别 | Trials | A: Chain Base SR (%) | B: Chain Reuse SR (%) | ΔSR_ZS [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| `bowl_in_bowl_stacking` | 300 | `0.00` | `0.33` | `+0.33` `[+0.00, +1.00]` |
| `drawer_articulation` | 100 | `0.00` | `0.00` | `+0.00` `[+0.00, +0.00]` |
| `novel_obj_cookie_box_target` | 100 | `7.00` | `2.00` | `-5.00` `[-11.00, +0.00]` |
| `novel_obj_ramekin` | 200 | `0.00` | `0.00` | `+0.00` `[+0.00, +0.00]` |
| `rearranged_cabinet` | 100 | `0.00` | `6.00` | `+6.00` `[+2.00, +11.00]` |
| `rearranged_stove` | 100 | `0.00` | `0.00` | `+0.00` `[+0.00, +0.00]` |
| `table_or_plate` | 100 | `0.00` | `0.00` | `+0.00` `[+0.00, +0.00]` |

### 2.2 10 个未见组合任务逐任务零样本 SR（Default 2-Seed Pooled, 1000 trials）

| 未见组合任务 | A: Chain Base (%) | B: Chain Reuse (%) | ΔSR_ZS (pp) |
| :--- | :---: | :---: | :---: |
| `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box` | `7.00` | `2.00` | `-5.00` |
| `pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin` | `0.00` | `1.00` | `+1.00` |
| `pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet` | `0.00` | `6.00` | `+6.00` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin` | `0.00` | `0.00` | `+0.00` |
| `pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin` | `0.00` | `0.00` | `+0.00` |

### 2.3 Grasp / Placement 失败分解（Default 1000 局）

- **A: Chain Base**: `{'grasped_wrong_place_or_drop': 140, 'success': 7, 'wrong_bowl_grasped': 175, 'never_grasped_approach_fail': 678}`
- **B: Chain Reuse**: `{'grasped_wrong_place_or_drop': 187, 'success': 9, 'wrong_bowl_grasped': 165, 'never_grasped_approach_fail': 639}`

## 3. 四大研究问题诚实回答与机理诊断

1. **Chain Encoder + Chain Policy 能否直接执行 Combination？**
   - **不能（严格零样本闭环 SR 全面塌缩至 0.4%–4.0% 地面区间）**：5%-Chain `A_base`（`0.70%`）、5%-Chain `B_reuse`（`0.90%`），即便扩展至 20× 全量 100%-Chain 动作训练的 `BPP-Scratch`（`4.00%`）与 `X_Res_Vis + E19 G2`（`4.00%`），在零目标域训练下均从 Chain 的 `58%–81%` 断崖式跌至 `~0.7%–4.0%`。仅靠推理期 Combination Demo 上下文，无法让只在 Chain 场景动作流形上训练的下游策略直接完成新物体与重排布局的 Pick-Place 组合。

2. **Reuse 是否改善完整系统的 Zero-shot Transfer？**
   - Default（1000 局配对）：`A_base 0.70%` vs `B_reuse 0.90%`（`ΔSR_ZS = +0.20 pp`, 95% CI `[-0.6, 1.0]`, `p = 8.036e-01`）；Shifted（500 局配对）：`ΔSR_ZS = -0.20 pp`（`p = 1.000e+00`）；Default+Shifted 合并（1500 局配对）：`0.80% → 0.87%`（`ΔSR_ZS = +0.07 pp`, 95% CI `[-0.53, 0.67]`, `p = 1.000e+00`）——**在 1% 地面区间内与零差异统计不可区分**。
   - 物理接触/抓取率对比：`A_base` 在 `32.2%` 局次中成功碰触/抓起物体（`never_grasped=67.8%`），`B_reuse` 为 `36.1%`（`never_grasped=63.9%`）。在整体闭环被下游 Chain 策略域绑定锁死在 ~1% 地面区间时，Reuse 的上游表征优势无法单独突破下游策略的动作分布墙。

3. **纯视频 Reuse 是否比全量动作监督的 Chain Policy 更具有跨任务迁移能力？**
   - **不能在零样本策略迁移下直接超越（全量 100%-Chain `BPP-Scratch` 与 `E19 G2` 均仅 `4.00%`，5%-Chain `B_reuse` 为 `0.90%`）**。更关键的对照是联合 E30 与 E30-ZS：**全量 100%-Chain 动作监督（13,995 条）同样无法带来零样本跨 Benchmark 泛化（同样塌缩至 `4.00%`）**；而一旦在目标域仅提供 **5%（369 条）动作标注** 重训下游策略，冻结的纯视频 Reuse 编码器立即将 SR 推升至 **`33.33%`**（相对 Base 合并 `+2.13 pp, p=0.0297`，未见物体 `ramekin +10.67 pp`）。这清晰界定了 Reuse 行为表征的真实作用边界：它是**高效跨 Benchmark 上游表征先验（few-shot/low-label transfer）**，但不能替代目标域下游策略对新物体/布局动作流形的适配。

4. **失败主要来自行为表征、视觉域偏移，还是下游策略的任务分布绑定？**
   - **决定性证据链直接指向“下游策略的任务分布绑定（主因）+ 腕部视觉域偏移（次因）”，而非上游行为表征失效**：
     1. **排除上游行为表征失效**：同一组完全冻结的 Chain `B_reuse` 编码器在 E30 中不改一比特权重，Combination Unseen-10 线性 Action Probe R² 高达 **`0.8326`（5%）/ `0.8797`（100%）**，且仅换用 5% Combination 下游策略即达 **`33.33%`（`novel_obj_ramekin 67.67%`）**——证明上游 `(M, 4, 768)` 行为 Token 已经准确编码了 Combination 的动作语义。
     2. **证实下游 Chain 策略任务分布绑定（主因）**：无论上游是原始 CLIP（`BPP-Scratch`）还是冻结行为编码器（`E19 G2` / `E29 A/B`），只要下游扩散策略只在 Goal Chain 场景训练，它在 Combination 上即出现大规模 `never_grasped_approach_fail`（~48–68%）与 `wrong_bowl_grasped`（~16–27%）——策略把 Chain 场景的固定件坐标系（例如炉灶在右侧 `y=+0.21` 而 Combination 在左侧 `y=-0.14`）与单碗抓取先验硬编码进了扩散解码器与 Visual-Skip 分支，导致零样本 SR 被压死在 0.4%–4.0%。
     3. **视觉域偏移放大抓取误差（次因）**：冻结 Goal-Chain CLIP 腕部相机在 Combination 上的最近邻余弦从 `0.7476` 降至 `0.5342`（新物体饼干盒、陶瓷碗与双黑碗），进一步削弱零样本阶段 `h_q` 的视觉对齐精度。

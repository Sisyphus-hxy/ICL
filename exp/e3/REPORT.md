# E3 · 预训练策略上的 RGB latent residual 跨任务评测

在 28 个严格留出任务、168 个官方 donor–query 配对中，使用预训练 Action Head 后，关闭 residual 成功 11/168（6.5%），开启后成功 15/168（8.9%），净增 4 对，即 **+2.38 个百分点**。其中 5 对从失败变为成功、1 对从成功变为失败、162 对不变。能在个别固定配对上验证独立的 residual 收益，当前实验还不足以证明稳定的跨任务泛化增益。原生示范条件在同一批配对上成功 126/168，说明更大的性能差距出现在从原生示范条件切换到 RGB latent 这一环。

## 闭环成功率

| 测试集 | 任务数 | 原生示范 + 预训练策略 | RGB latent，residual 关闭 | E3，residual 开启 | E0 几何迁移 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ContextFlow | 8 | 19/48（39.6%） | 9/48（18.8%） | 12/48（25.0%） | 25/48（52.1%） |
| BPP Spatial | 10 | 58/60（96.7%） | 2/60（3.3%） | 3/60（5.0%） | 41/60（68.3%） |
| BPP Chain | 10 | 49/60（81.7%） | 0/60（0%） | 0/60（0%） | 21/60（35.0%） |
| 受控 procedure | 2 | 2/6（33.3%） | 0/6（0%） | 0/6（0%） | 0/6（0%） |

RGB 两臂加载同一 Stage A/B checkpoint，逐对固定 donor、query、初态、重规划周期、噪声和最大步数，推理时切换 residual。原生 BPP 使用发布的完整 prompt 和扩散 Action Head。CF 表格采用发布配置的原生、RGB 与 RGB + Transfer 三个推理臂。与训练精度匹配的 FP32 三臂均为 0/48。完整原生示范和 FP32 缓存推理同时涉及精度、示范槽位与批量计算的变化，无法仅凭成功率把两条路径的差异归因于单个因素。这里的成功率对应 E2 配对和控制步数预算，CF 每对 327–954 步，BPP 官方对为 504–1,383 步。E0 逐对复用相同预算的既有几何控制结果。168 个官方对与 6 个受控对分别计分，共执行 678 条预训练策略闭环轨迹，另联接 174 条既有 E0 记录。严格留出指 E3 的拟合与模型选择均未使用这些任务，原始策略沿用各自发布 checkpoint 的预训练范围。[逐对记录](outputs/evaluation/pair_results.csv) · [各任务](outputs/evaluation/task_results.csv) · [完整性检查](outputs/evaluation/verified.json)

CF 在发布配置下 4 胜、1 负、43 平，提高 6.25 个百分点。milk 入篮从 2/6 到 4/6，从饼干盒取黑碗放到盘上也从 2/6 到 4/6。tomato sauce 入篮从 5/6 回落到 4/6。其余 5 个任务开关打平。CF 原生示范的 19 次成功分别来自 Object 的 12 对和 Spatial 的 7 对。

BPP Spatial 为 1 胜、0 负、59 平，提高 1.67 个百分点。翻转发生在“从木柜顶层抽屉取出黑碗并放到盘上”，donor layout 19、query layout 47。Transfer 在第 191 步成功，关闭时用完 606 步。BPP Chain 的 60 对全部打平。

按任务重采样 20,000 次，成功率差的 95% bootstrap 区间在 CF 为 [−4.17, 18.75]、BPP Spatial 为 [0.00, 5.00]、合并为 [−0.60, 6.55] 个百分点。整项任务内同时交换开关标签的双侧精确检验给出 CF *p* = 0.500，合并 *p* = 0.375。实验只有一组训练种子和每对一条固定采样噪声序列，区间反映本批任务间的差异。初始的全 FP32 口径单列为敏感性分析，168 对为 1 胜、0 负、167 平。[配对效应](outputs/evaluation/paired_changes.csv)

## 策略对示范的响应

冻结原始策略后，在 Stage A 内部验证任务上固定 query、当前观测、文字指令和采样噪声，更换输入的示范。表中 MSE 对完整原生 7D action chunk 与 query GT 计算，每组 48 个 chunk。

| 策略 | 正确示范 MSE | 其他任务示范 MSE | 训练集平均条件 MSE | 换示范的动作 RMS | 正确优于错配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BPP Spatial | 0.0393 | 0.0558 | 0.0487 | 0.0897 | 36/48 |
| ContextFlow | 0.1391 | 0.1543 | 0.1589 | 0.1060 | 38/48 |

两个策略的采样动作都随示范改变，正确示范也降低了平均动作误差。原生示范与 RGB 条件的比较同时改变了可用的示范模态、特征表示，以及 BPP 的变长示范序列压缩。这个差距不能单独分配给 Encoder 或 Adapter。两者通过预先用于启动 Stage B 的条件利用检查，实验采用冻结策略。闭环结果显示，这一检查不足以保证操作成功。Chain 的 RGB 拟合子集只有 **1 个任务、50 条 episode**，Stage A 只提取了其中 12 条教师示范。2,352 个有向训练对全部来自该任务，内部验证没有独立 Chain 任务。Chain 的 0/60 同时受示范覆盖和条件对齐影响，当前数据无法估计其单独的 Transfer 效应。[干预明细](outputs/stage_a/demo_intervention.csv) · [教师 ID](outputs/alignment_targets) · [训练与验证划分](../e2/outputs/split.json)

受控的 narrow/wide 交换固定每对原有的 donor layout 和 query，只切换示范 procedure。关闭和开启 residual 后，交换造成的首个执行 chunk 平均 RMS 变化分别为 0.00102 和 0.00112。两臂在正确示范与交换示范下各自都是 0/6 成功，按目标 procedure 或所输入 procedure 计算的 fidelity 均为 0/6。原生 BPP 虽然完成 2/6 次操作，按搬运物体净距判断的目标 procedure fidelity 也是 0/6。样本内可检测到动作变化，交换未产生可验证的程序执行差异。[逐对交换、净距和 fidelity](outputs/evaluation/procedure_results.csv)

## 训练与失败分析

- Stage A 使用两张 RTX 6000D，单卡 12 条完整示范，全局 batch 24，梯度累积 1。共享 Behavior Encoder 学习率 0.0001，各 checkpoint 的 Adapter 学习率 0.002。初次混合精度试跑出现非有限值，正式训练全程 FP32，并检查梯度有限性。600 次更新后，按内部验证选第 540 步。
- Stage B 仅更新两层 residual MLP 的 12,400 个参数。BPP 每次更新 4 个正对，每对监督 16 步。CF 每次 2 个正对，每对监督 50 步。两张卡交替处理对应策略，每个更新只用一个策略的 batch。共 300 次更新，CF 150、Spatial 100、Chain 50，学习率 0.002，梯度累积 1。两阶段均用 AdamW，固定学习率、weight decay 0.01、梯度范数上限 1。未追加 LoRA 训练。[运行参数和权重哈希](outputs/provenance.json)
- Stage B 每次在 CF、Spatial 各 12 个固定验证 chunk 上选权重。选中第 90 步时，原生损失相对关闭 residual，在 CF 降低 0.64%，在 Spatial 升高 0.49%。到第 300 步 CF 升高 4.79%。该选择只使用拟合侧的验证任务。下图的训练散点为记录更新时的单批 loss，验证曲线使用固定验证数据。[Stage A 原始数值](outputs/stage_a/curve.csv) · [Stage B 原始数值](outputs/stage_b/curve.csv)
- 在 CF、Spatial、Chain 测试对上，residual 对 latent 的相对改变量中位数依次为 2.51%、3.16%、2.19%。在最初的 FP32 消融中，首个执行 chunk 的动作 RMS 均值依次为 0.00429、0.00572、0.0000751。CF 在发布配置下的首个执行 chunk 动作 RMS 均值为 0.00362。Chain 的动作对 residual 尤其不敏感。受控 procedure 的 latent 相对改变量中位数仅 0.26%。[逐对 latent、memory 和几何变化](outputs/evaluation/residual_diagnostics.csv)
- 在失败的 Spatial 和 Chain 轨迹中，两种 RGB 方法都实际发出了闭爪指令。关闭 residual 时，首次闭爪的 EEF 位置距 GT 首次闭爪位置的中位误差分别为 26.8 和 105.4 mm，开启后为 27.4 和 105.1 mm。该距离衡量抓取时空偏差，单靠它无法确定物体接触或后续放置的失败原因。CF 发布配置在发出闭爪指令的失败轨迹上，对应误差为 127.8 和 131.7 mm。另外，关闭时有 2 条失败轨迹全程未闭爪，开启时有 3 条。[失败诊断](outputs/evaluation/failure_diagnostics.csv)

![Stage A 的训练和验证曲线](outputs/stage_a/curve.png)

![Stage B 的训练和相对 residual 关闭时的验证曲线](outputs/stage_b/curve.png)

## 原生接口和输入检查

BPP 两个 checkpoint 均严格加载发布权重，原生 prompt 路径与 E3 读取其缓存后的固定噪声采样，在抽查的完整 16×7 动作上逐元素一致。CF 的 E3 条件接口位于原生示范压缩器之后，保留当前相机、指令与 proprio。实际 RGB 推理使用 64 帧 donor 的冻结 V-JEPA 2.1 特征，Transfer 额外读取具名物体的初态几何差。闭环 action-chunk 直接由对应预训练 Action Head 生成。[BPP 加载记录](outputs/stage_b/policy_loading.json) · [BPP Spatial 数值校验](outputs/validation/spatial.json) · [BPP Chain 数值校验](outputs/validation/chain.json)

从合并数据读取的 CF 16 条官方 donor，与独立读取的 LeRobot parquet 在两路采样 RGB、proprio 和 action 上逐元素一致。在一个 milk query 上，直接渲染与官方相机观测在初态、一步动作后分别比较了主相机和腕相机。4 次比较的平均绝对像素差范围为 0.0013–0.5873（0–255）。上下翻转后为 53.85–65.38。这个检查覆盖一个初态和一次动作。CF 原生缓存路径与完整原生路径在一个固定噪声的验证 chunk 上相差 RMS 0.00620（最大绝对差 0.01631），高于预设的 0.002，所以表中以完整示范路径作为 CF 原生基线。全示范批量试跑曾中断，正式发布配置改用部署的单样本采样并按 case 续跑，所有统计只读最终封存的轨迹。发布配置中用真实示范压缩结果复核完整槽位接口，同一验证 chunk 的 RMS 差为 0.00616。正式 residual 对照始终在同一个接口内切换。[donor 核查](outputs/validation/cf_donors.json) · [相机核查](outputs/validation/cf_sensors.json) · [FP32 动作核查](outputs/validation/cf.json) · [发布配置动作核查](outputs/validation/cf_release.json)

两张实测卡为物理 2 和 4 号 NVIDIA RTX 6000D。实验使用本地策略权重、现有特征和官方配对，全程离线。[复现命令、模型接口与参数](README.md) · [宿主机 GPU、CUDA 和 EGL 映射](../AGENTS.md)

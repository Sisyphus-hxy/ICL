# E3 · RGB Behavior Latent Transfer + Pretrained ICL Policy

从仓库根目录运行。E3 使用本地 V-JEPA 2.1 特征、现有任务、两套原生模拟器和发布的策略权重。训练及评测所需的 episode、正对和测试清单来自 `datasets/behavior_transfer` 与 E2。实测闭环数据见 [实验报告](REPORT.md)。

```bash
bash e3/run.sh teachers
bash e3/run.sh align
bash e3/run.sh transfer
bash e3/run.sh rollout
bash e3/run.sh parity
bash e3/run.sh report
```

启动器默认选择物理 2、4 号 RTX 6000D。也可用环境变量 `E3_GPUS` 传入两张空闲 RTX 6000D 的 UUID，以空格分隔。每个 GPU 阶段检查活动计算进程并分别执行真实 CUDA 运算。本次物理 2 号卡确认归用户使用后，续跑时用 `E3_SHARED_GPU_UUID` 对该 UUID 放行。PyTorch 运行在 BPP 的 cu128 环境，JAX 在 ContextFlow 环境中通过 `CUDA_ROOT=/usr/local/cuda-12.8` 使用本机 ptxas。模拟器子进程通过 EGL 在同一对卡上渲染。没有外部模型 API 调用。[宿主机映射](../AGENTS.md)

## 条件接口与不同策略的训练目标

- Donor 使用整条示范固定采样的 64 帧 agentview RGB。E2 缓存每条示范的冻结 V-JEPA 2.1 特征，形状为 32×8×8×768。E3 用 E2 Phase 1 已验收的共享 Behavior Encoder 初始化，输出 16×48 个时序特征。Stage A 更新 Encoder，之后冻结。两个 benchmark 使用同一套 Encoder（297,948 个参数）和 Transfer 参数。
- BPP 从两个发布的 LIBERO-Gen checkpoint 严格加载 `state_dicts["model"]`。其 `prompt()` 将示范编码为供当前观测 cross-attention 读取的 cache。Stage A 将教师 cache 的**有效位置**沿时间插值为 16 个位置，Adapter 预测 16×768 memory。原生基线使用实际 donor 的完整 cache 长度。两个独立预训练 checkpoint 各有一个 37,888 参数的轻量 readout。每次重规划均使用最新双相机 RGB、EEF、双指两帧历史，在原生 `predict_action` 中进行 16 步扩散采样。16 步预测动作包含 3D 平移、6D 旋转和夹爪，转回 7D OSC 后执行至多 12 步。[BPP 接入](bpp.py)
- ContextFlow 的训练和第一组闭环采用本地 `ContextFlow_run1/19999`，权重和模型运算均设为 float32，沿用本仓库已有的 demo-encoder probe 与 checkpoint normalization。发布配置的闭环复核使用相同 checkpoint、训练产物和原始模块精度。上游 server 的 `inference_dtype` 选项控制权重恢复，模块运算精度还取决于模型配置。原始示范分别产生主相机、腕相机、状态、动作四组有效的 32×2048 压缩特征。虚设右腕相机的槽位在原策略中被 mask。E3 Adapter 映射到这四组有效槽位，当前图像、原生任务指令与掩码、query proprio、action expert 和 flow sampler 继续使用原路径。原生基线从指定 donor 的两路 RGB、状态和动作计算完整的四组 memory。每次预测 50 步动作，执行至多 5 步后重新观察。[CF 接入](cf.py) · [原生 midfix、loss 与采样入口](../ContextFlow/src/openpi/models/contextflow.py)
- Adapter 对 16 个时序位置做可学习的线性混合与投影，按各 checkpoint 拟合子集的教师均值和尺度还原 memory。CF 的四组压缩槽位分别学习混合系数，Adapter 共 403,456 个可训练参数。测试时 RGB 模型仅使用 donor 的 JEPA 特征取得示范条件。监督教师读取 donor 原生 prompt 的动作和状态仅用于 Stage A 对齐。[模型](model.py)

## 训练参数与验收

| 参数 | Stage A · Conditioning Alignment | Stage B · Latent Residual Transfer |
| --- | --- | --- |
| 优化对象 | 共享 Encoder、各 checkpoint 的 Adapter | 共享两层 MLP，12,400 个参数 |
| 一次更新的有效 batch | 24 条完整示范，每张 RTX 6000D 处理 12 条 | BPP 4 个正对，CF 2 个正对，每对 1 个 query chunk |
| 总更新次数 | 600 | 300 |
| 更新频率 | 每 6 次 CF 3、Spatial 2、Chain 1 | 每 6 次 CF 3、Spatial 2、Chain 1 |
| 优化器 | AdamW，Encoder LR 0.0001，Adapter LR 0.002 | AdamW，Transfer LR 0.002 |
| 共用设置 | 固定 LR，betas (0.9, 0.999)，weight decay 0.01，全局梯度范数上限 1，梯度累积 1 | 同左 |
| 训练种子 | 43 | 135 用于配对、时刻和噪声种子 |
| 精度 | FP32，输入前将 fp16 JEPA 缓存转为 FP32 | 原生策略和 Transfer 使用 FP32 |
| 选权重 | 每 20 步评估一次，取 CF 与 Spatial 内部验证的平均标准化 memory MSE 最低者 | 每 30 步在固定正对、时刻和噪声下计算相对 residual=0 的原生 loss 变化，按 CF、Spatial 均值选取 |
| 本次选中的更新 | 540 | 90 |

Stage A 从 E2 拟合任务每任务最多抽 12 个教师示范，共覆盖 CF 324、Spatial 377、Chain 12 条。另在内部验证任务每任务选 6 个示范，以每个 readout 的拟合集标准差归一化 memory 误差。两张卡训练同一 Encoder。拟合与内部验证任务、E1 官方留出任务保持隔离。[教师示范 ID](outputs/alignment_targets) · [Stage A 曲线](outputs/stage_a/curve.png) · [数值](outputs/stage_a/curve.csv)

对齐后在内部验证任务固定 query、指令和噪声，执行原生采样，分别输入正确正对 donor、其他任务 donor 和拟合集均值 memory。验收比较生成的原始 7D action chunk 对 GT 的 MSE 和配对换示范时的动作 RMS。Spatial 和 CF 各有 48 个 query chunk。Chain 的内部验证没有独立任务，单列训练覆盖，未计算这一验收值。[干预明细](outputs/stage_a/demo_intervention.csv) · [验收汇总](outputs/stage_a/action_validation.json)

Stage B 从 E2 拟合子集的同 procedure 跨 layout 正对中先抽任务再抽有向对，存量为 CF 30,140、Spatial 56,896、Chain 2,352 对。按当前帧及数据记录的 `action_offset` 取连续 GT chunk，优先抽取完整窗口。过短 episode 复制末动作填满。BPP 使用 checkpoint 对应的 diffusion loss，CF 使用原生 flow-matching loss。两张卡分别承载 BPP 和 CF 策略，交替更新同一个 Transfer。CF 通过本地子进程回传 loss 对 memory 的导数给 PyTorch。几何输入使用具名物体的初始平移差、相对旋转，沿用 E2 的两层 residual 和零几何约束。训练后逐张量核实 Encoder 和 Adapter，检查 BPP 策略没有参数梯度。JAX 求导变量只有 memory。[Stage B 曲线](outputs/stage_b/curve.png) · [数值](outputs/stage_b/curve.csv)

## 配对评测

- BPP 和 CF 均执行 `native`、`identity`、`transfer`。CF 同时比较发布配置下的 `native_release`、`identity_release` 和 `transfer_release`。发布入口建议按 FP32 加载权重，模型配置使用 BF16 运算。三臂逐样本调用原生 `sample_actions`，保留虚设右腕的 32 个屏蔽位置，原生臂输入完整示范，两个消融臂输入 Adapter 输出。先按原批量大小生成噪声，再取该样本所在 lane，六臂逐 chunk 共用同一初始噪声。发布配置的复核只做推理，权重选择与训练预算保持一致。
- 两个 RGB 消融臂加载完全相同的 Stage A/B 权重。每个 query 的初态、执行预算、动作重规划周期都相同，区别是是否把几何 residual 加回 donor latent。权重选择在内部验证任务上完成。
- 沿用 E2 对 168 个官方配对及 6 个受控 procedure 配对的 case 定义、初态与预算。每次重置验证具名物体初始几何，各臂记录当前双相机图像和 proprio 的哈希。E0 从相同 case 和预算的已有闭环记录逐对联接，其控制器可以使用物体几何。GPU 批量推理中已结束的 lane 保持固定位置，其他 case 的采样噪声保持配对。轨迹逐 case 原子写入，重启会核对权重签名。[配对清单](outputs/evaluation/cases.json)
- 受控场景额外运行 `identity_swap` 和 `transfer_swap`，在同一 donor layout 交换 narrow/wide，保留原几何差、query 和目标。以真实搬运物体相对初态升高 35 mm 的区间测净距，要求环境成功、区间存在、最小净距为正且最接近目标 procedure 的参考净距。另按实际输入的 donor procedure 评分。E0 沿用原档案的 procedure 分段。所有后验轨迹指标只在 rollout 封存后读取 query GT。
- 成功率以有向 donor/query 配对计数。对开关 residual 的差值报告配对胜、负、平，以任务为重采样单位给出任务宏平均差的 bootstrap 区间。实验仅使用一组训练种子和每对一条固定噪声序列。[逐对结果](outputs/evaluation/pair_results.csv) · [配对差值](outputs/evaluation/paired_changes.csv)

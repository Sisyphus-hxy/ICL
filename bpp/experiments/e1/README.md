# BPP-LIBERO-Gen · E1

正式评测用 308 个训练任务条目拟合一套共享 E1 权重，在官方 20 个未见任务上评分。空间组合和 goal chain 共用同一 checkpoint。[实验报告](../../../contextflow_probe/e1/BENCHMARK_REPORT.md) · [复现命令](../../../contextflow_probe/e1/README.md)

训练与测试任务、各自的示范数和测试配对数见[划分表](outputs/shared/bpp/official/task_split.csv)。共享权重保存在 [weights](outputs/shared/bpp/official/weights)，官方测试任务的成功率和轨迹误差见[逐任务结果](outputs/shared/bpp/official/metrics_summary.csv)。

`outputs/training_records` 保存固定版本官方 HDF5 的动作、状态与恢复的物体姿态。历史逐任务训练的对照保存在各自原目录，说明见[历史报告](../../../contextflow_probe/e1/NATIVE_REPORT.md)。

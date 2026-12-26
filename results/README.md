# 汇总数据说明

[实验报告](../RESULTS.md)中的正式成绩取自各版本的 H100 评测。这里保留按版本、平台或轮次汇总的数值。准确率、召回率和排序指标用 0–1 的小数表示，报告正文显示为百分比。损失保留日志中的数值。

| 文件 | 记录单位 | 内容 |
|---|---|---|
| [metrics.json](metrics.json) | 实验版本和平台，或检索优化等级 | 正式测试、最佳验证轮次、样本量、输入冲突计数及 V3 测试矩阵 |
| [bert_epochs.csv](bert_epochs.csv) | 每版本每轮，共 30 行 | BERT 训练与验证损失 |
| [task2_epochs.csv](task2_epochs.csv) | 每版本每平台每轮，共 90 行 | 分类训练和验证指标，含 V3 的各类召回与排序指标 |
| [task2_recall.png](task2_recall.png) | V3，每平台各 15 轮 | O2、O3 的验证召回，虚线标出最终使用的轮次 |

## 读数规则

- `v1` 是原版，`v2` 是合并版，`v3` 是第三版。Task 1 只在 V1 运行。`true_targets_per_query` 的键为每次查询的有效答案数，值为相应的查询次数。
- `selected=1` 表示当轮权重被用于最终测试，按最高验证准确率选取，平局保留首次最佳。V3 的 arm64 第 6、8、15 轮并列。验证数据中空白表示该版本未记录该指标。
- `train_loss` 在 V1、V2 是交叉熵，在 V3 包含排序项。`train_ce` 单列 V3 交叉熵，`train_pair_loss` 是所有有效训练对的平均损失。由于优化目标按逻辑批次计算，一轮的总损失不能用两个全局均值直接相加复原。
- `recall_O0` 到 `recall_O3` 均来自验证集。`pair_order_accuracy` 和 `pair_both_correct_rate` 以 `val_pairs` 为分母，前者排序平局计半分，后者要求两个四分类预测都正确。V3 正式测试召回和混淆矩阵在 JSON 的 `test_recall`、`test_matrix_true_by_pred_O0_to_O3` 中，行是真实等级，列是预测等级。
- `conflicting_rows` 统计处于多标签输入组的实例数，`ceiling_correct` 是相同输入固定预测时能命中的最多实例数。用后者除以 `test_n` 可复核报告中的上限。
- V1、V2 的正式准确率、BERT 损失及 Task 2 常规训练输出按原始日志保留四位小数精度。V3 验证准确率取逐轮诊断记录，测试准确率取归档里的精确命中数与样本数之比。三版的测试集构成不同。

## 核验与重绘

模型作业号见 JSON。V1 的检索候选统计和输入上限来自作业 1771471，V2 的上限来自 1800136，V3 的上限来自 1800507。V3 训练作业 1800508 记录了逐轮配对指标和测试混淆矩阵，作业 1803623 用[复核脚本](../verify_task2_v3.py)重新读取了训练归档。文件中不含逐函数预测、路径或权重。

安装支持 pngcairo 的 gnuplot 后，可在仓库根目录运行 `gnuplot results/task2_recall.gp` 从 CSV 重绘图表。图表脚本见 [task2_recall.gp](task2_recall.gp)。

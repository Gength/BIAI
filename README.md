# BIAI · Order Matters 复现

复现 Yu 等人在 AAAI 2020 发表的 [Order Matters: Semantic-Aware Neural Networks for Binary Code Similarity Detection](https://cdn.aaai.org/ojs/5466/5466-13-8691-1-10-20200511.pdf)。模型从二进制函数的控制流图提取三类信息，用 BERT 表示基本块语义，用 MPNN 与 GRU 聚合结构，用 11 层 ResNet 编码邻接矩阵中的节点顺序。

**[实验结果与论文对照](RESULTS.md)** · [汇总指标](results/metrics.json) · [逐轮验证数据](results/task2_epochs.csv)

| 任务 | 本仓库的实验 | 测试结果 |
|---|---|---|
| Task 1 跨平台函数检索 | V1，x64 查询 arm64 全候选池 | Rank@1 在 O2 为 82.54%，O3 为 70.46% |
| Task 2 优化等级四分类 | V3，分别训练两个平台 | x64 准确率 73.36%，arm64 准确率 74.98% |

Task 1 只在 V1 运行。V3 同时改变数据清洗、划分与训练目标，结果不能直接用来衡量单项改动的收益。各轮数据和评测条件与原论文也有差异。

## 阅读顺序

1. [实验报告](RESULTS.md)汇总三个版本的样本范围、论文差距、混淆矩阵、训练曲线和运行记录。
2. [原版数据审计](TASK2_AUDIT.md)核对 ELF 机器码、angr 反汇编和归一化的影响。
3. [原版验证集混淆](TASK2_CONFUSION.md)检查 O2/O3 偏向和决策边界。
4. [合并版差距分析](TASK2_GAP.md)在相同样本上比较新旧模型，检查库代码来源和跨集合输入重叠。

## 运行条件

运行环境使用 Python 3.12、PyTorch 2.13、Transformers 5.15、angr 9.3.2 和 Capstone 5.0.7。依赖由 [uv.lock](uv.lock) 固定。普通开发机可以从仓库根目录运行合成数据测试。

```bash
uv sync --locked
uv run python -m unittest discover -s tests -p 'test_*.py' -v
```

集群脚本面向 Slurm 和 Apptainer。登录节点只做静态检查、轻量 CPU 测试和提交作业。数据解压、正式训练和 GPU 测试均在计算节点执行。每次实验最多申请并使用一张 GPU。

### 数据与镜像

实验使用课程 Dataset-1。需要自行准备有权使用的 `Dataset-1.zip`，存放在工作区的 `data/` 下，邻接文件 `Dataset-1.zip.sha256` 首列为校验值。本次输入 SHA-256 为 `f45edac9a7414c3bef77b271bcba083656e148d08d2da8ed5d667d887af35e46`。

工作区默认是 `/hnvme/workspace/b271dd13-biai`。移植到其他集群时，需要同步调整 [paths.py](paths.py)、[容器入口](containers/python.sh)、镜像构建与作业脚本中的工作区路径、分区和 GPU 型号。仓库只包含代码、文档和汇总指标。数据、SIF、模型权重、原始日志和逐样本诊断文件留在集群。

```bash
mkdir -p logs
sbatch containers/build.sh
```

镜像构建成功后，按所需版本选择入口。各入口的上游数据须先准备完成。

| 入口 | 作用与前提 |
|---|---|
| [`./submit_pipeline.sh`](submit_pipeline.sh) | V1。依次进行 CFG 提取、数据划分、预训练、检索和分类，按阶段压缩保存 |
| [`sbatch audit_task2.sh`](audit_task2.sh) | 用 V1 归档核对原始 ELF 与模型输入，生成随作业号命名的审计文件 |
| [`./submit_task2_repairs.sh`](submit_task2_repairs.sh) | 从 V1 归档构建清洗版、寻址版、数值版与合并版，并用旧权重诊断验证集 |
| [`./submit_task2_combined.sh`](submit_task2_combined.sh) | V2。基于合并版数据重新预训练，随后两个平台共用一张 H100 |
| [`./submit_task2_gap.sh`](submit_task2_gap.sh) | 读取 V1、V2 和原始审计文件，复核预测与库代码来源 |
| [`./submit_task2_v3.sh`](submit_task2_v3.sh) | V3。完成清洗、划分和 CPU 验收后，申请一次单卡训练作业，先预训练再并行分类 |

**归档依赖。** V2 诊断和 V3 入口绑定了本次实验的归档。[诊断脚本](task2_gap.py)使用特定 V2 运行目录及作业号，[输入复核](task2_gap_inputs.py)读取 `task2-audit-1771760.json.gz`，[V3 索引](task2_v3_index.py)校验合并版数据与 `libraries-1800141.json.gz` 的文件摘要。用新作业独立重建时，需要先核对输入版本、函数范围和库函数匹配清单，再对应更新这些路径、编号和校验值。仅克隆仓库无法直接恢复原训练状态。仅加载自己生成的本地数据与权重。

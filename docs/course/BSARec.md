# BSARec 复现指南

项目将 Shin 等人在 AAAI 2024 提出的 BSARec 接入 ReChorus 2.0，在 Amazon Grocery 和 MovieLens-1M 上与框架内的 SASRec、GRU4Rec 比较，并用同一实现的 `α = 0` 版本检验频域分支。 [BSARec 论文](https://arxiv.org/abs/2312.10325) · [ReChorus 官方仓库](https://github.com/THUwangcy/ReChorus)

## 环境

本项目基于 ReChorus 提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。实测使用 CPython 3.14.2、PyTorch 2.10.0+cu126、CUDA 12.6 和 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）。以下命令在仓库根目录运行。

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-course.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

按设备选择对应的 PyTorch 安装包。实验脚本的 `--gpu` 默认使用设备 `0`，传入空字符串可切换 CPU。 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)

## 数据准备

```bash
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o data/MovieLens_1M/ml-1m.zip
python scripts/prepare_grocery.py
python scripts/prepare_movielens.py
python scripts/audit_data.py
```

1. **Grocery** 复用框架提供的用户级留一划分。原始验证和测试负例列表有重复项，脚本保留每个原候选的首次出现，并用固定种子从合法候选均匀补齐。每个样本有 99 个不同的负例，均排除该用户的已知正例。修复验证集 6,336 行、测试集 6,363 行，训练数据与原始文件逐字节一致。
2. **MovieLens-1M** 从原始归档读取评分，用 SHA-256 校验源文件。依据框架 notebook，将评分至少 4 星视为正例，做 5-core 过滤，按全局时间跨度的 80% 和 90% 切分，验证及测试集保留训练阶段已出现的用户和物品。以 `Asia/Shanghai` 固定日历日的计算。序列模型使用用户、物品和时间，生成文件保留这三列及评估负例。 [GroupLens 原始数据与使用条件](https://grouplens.org/datasets/movielens/1m/) · [ReChorus 官方 notebook](../../data/MovieLens_1M/MovieLens-1M.ipynb)
3. **序列与候选检查** 通过 ReChorus 的 `SeqReader` 验证数据，对每个阶段抽查 50 条历史并核对全部评估候选。以框架的确定性顺序处理时间戳相同的交互。分组边界使用验证集中可见历史条数的三分位点。Grocery 边界为 4 和 7，MovieLens-1M 为 114 和 249。分组使用截断前的历史次数，模型实际最多读取最近 50 次。

| 数据集 | 用户 | 物品 | 训练交互 | 验证交互 | 测试交互 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amazon Grocery | 14,681 | 8,713 | 121,892 | 14,681 | 14,681 |
| MovieLens-1M | 6,032 | 3,125 | 568,761 | 2,562 | 2,874 |

MovieLens 原始归档、生成的数据、运行日志和权重保存在本地。审计结果在 `course_runs/data_audit.json`，包含划分统计和输入文件 SHA-256。

## 训练与评估

```bash
python scripts/run_experiments.py smoke
python scripts/run_experiments.py tune
python scripts/run_experiments.py final
python scripts/summarize_experiments.py
python scripts/plot_history_effects.py
```

`smoke` 在两个数据集上分别运行三个模型和消融版，每组一个训练轮次。`tune` 用种子 2026 跑每个模型的两组选项，最多 8 轮，仅用验证集 NDCG@10 选配置。`final` 读取选定配置，用种子 2026、2027、2028 完成 24 组训练，每组最多 25 轮，早停依据为验证集 NDCG@10。两条基线保留各自框架内的排序损失。BSARec 完整版和消融版共用交叉熵、超参数和种子，消融权重为 `α = 0`。

正式 CUDA 训练默认在同一个种子下并行运行两个数据集。同一数据集内的模型串行训练，每个种子下两个数据集跑完才进入下一个种子。显存紧张时加 `--dataset-jobs 1`。两个数据集的 BSARec 单轮短跑均验证了并行与串行的逐样本测试排名一致。

各组合通过框架的 `src/main.py` 运行。`course_runs/` 中的每个运行目录保存完整命令、输入文件校验值、日志、最佳验证检查点和最终指标。正式评估另保存逐样本目标名次，可重算总体和分组指标。验证集与测试集的评估都使用固定的 1 个正例和 99 个负例。汇总脚本核对每组的检查点指标和验证日志，并将验证集调参结果写入 `results/tuning.csv`。 [ReChorus 实验说明](../demo_scripts_results/README.md)

从新检出的仓库验证单组训练时，可先执行 `python scripts/prepare_grocery.py`，再执行 `python scripts/run_experiments.py smoke --dataset Grocery_TopK --model SASRec`。

## 正式实验结果

| 文件 | 内容 |
| --- | --- |
| [`data_audit.json`](../../results/data_audit.json) | 划分、候选校验和验证集分组边界。 |
| [`tuning.csv`](../../results/tuning.csv)、[`selected_configs.json`](../../results/selected_configs.json) | 12 次验证集调参和 6 组选定配置。 |
| [`per_seed.csv`](../../results/per_seed.csv)、[`overall.csv`](../../results/overall.csv) | 24 次正式训练的逐种子指标，以及各模型的均值和样本标准差。 |
| [`paired_effects.csv`](../../results/paired_effects.csv)、[`group_effects.csv`](../../results/group_effects.csv) | 按种子配对的完整模型减消融模型差值，以及按历史长度汇总的差值、样本数和用户数。CSV 中的指标用小数表示。 |
| [`history_effects.png`](../../results/history_effects.png)、[`PDF`](../../results/history_effects.pdf)、[`SVG`](../../results/history_effects.svg) | 两个数据集按历史长度分组的 NDCG@10 差值图，纵轴单位为百分点。 |

## 模型实现

| 论文方法 | ReChorus 实现 |
| --- | --- |
| 物品和位置嵌入，式 (4) | 将框架的批内右填充转换成固定 50 位置的左填充，叠加位置向量后归一化并应用 dropout。 |
| 频域与注意力的融合，式 (5)–(7) | 自注意力使用因果掩码和填充键掩码。频域分支对序列轴使用 FFT，按截止参数保留低频，用 `sqrt_beta²` 缩放高频残差，再以 `α` 融合两支。 |
| 前馈网络与推荐分数，式 (8)–(10) | 每层包含 GELU 前馈网络、残差及归一化，使用最后位置和候选物品嵌入的点积打分。 |
| 全物品交叉熵，式 (11) | 训练对所有真实物品打分，词表保留的填充 ID 0 排除在类别之外。评估阶段按框架候选集打分。 |

使用作者实现的相同权重和两条固定输入核对前向评分，关闭 dropout 时，`α = 0` 和 `α = 0.3` 两种配置的最大绝对误差低于 `1.2e-8`。交叉熵可反向传播，`α = 0` 的频域缩放参数梯度为零。作者原文使用的训练数据处理与全物品主评估和本项目的课程设置存在差异。 [论文及附录](https://arxiv.org/html/2312.10325) · [作者实现](https://github.com/yehjin-shin/BSARec/tree/c80bdc0f1a889b78fe9a27e2058389cc84caea84)

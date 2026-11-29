# 历史研究索引

最新主发布已升级为[无状态单 8-bit 轮换双方法](METHOD.md)与[300 轮正式归档](../outputs/mnist_stateless_8bit/results_full/)（移除了冗余 4-bit 固定边上传与切主重注册）。此前带 4-bit `ScoreProtocol` 的[旧轮换方法](HISTORICAL_ROTATING_4BIT_METHOD.md)与[五方法 300 轮归档](../outputs/mnist_rotating_comparison/results_full/)继续完整保留作历史对照；[近期四轮优化反证](RECENT_OPTIMIZATION.md)。

## 1. 原版 ESD、NormExp 和早期方法

| 方法或研究 | 实现与结果 |
| --- | --- |
| 原版 ESD 双通道蒸馏 | [原版完整说明](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/README.md) · [冻结方法文档](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/docs/METHOD.md) · [300 轮配对归档](../outputs/mnist_esd_distillation/results_full/) |
| NormExp、Hetero-SSFL 和 FedMKD | [验证入口](../experiments/relation_research/validated_distill.py) · [同轮次数据](../outputs/mnist_esd_distillation/results_full/curves.csv) · [预算内对照](../outputs/mnist_esd_distillation/results_full/budget_comparison.csv) |
| 早期稠密教师、公共伪簇三头与软教师 | [稠密教师](../outputs/mnist_dense_teacher/results_full/) · [公共伪簇三头](../outputs/mnist_pseudocluster_heads/results_full/) · [量化软教师](../outputs/mnist_soft_teacher/results_full/) |
| 优化器、支持度门控和读出诊断 | [原研究日志](../experiments/relation_research/RESEARCH_LOG.md) |

原版 ESD 在两个种子和 IID／Non-IID 四案例平均为 43.83%。与 Anchored 的配对仅使用 Dirichlet α=0.1 下的两个共同种子，原版对应平均 ACC 为 33.23%。

## 2. Lossless 和 Lossless56

- `lossless` 保留 112 候选，完整还原原版 uint8 报文。四种子 100 轮通信下降 22.49%，所有评估检查点逐端一致。
- `lossless56` 只取 56 个轮换候选。四种子第 100 轮通信下降 57.92%，平均 ACC 相对原版增加 0.22 个百分点，最大逐种子损失为 1.58 个百分点。
- 隔轮交换稠密教师在两个种子的 100 轮平均 ACC 下降 1.32 个百分点。4-bit 新量化的初筛未完整结束，原始已完成轨迹作为探索记录保留。

## 3. 额外通信信号

所有筛选沿用 MNIST 强 Non-IID。下表的差值以各实验同种子 Lossless 为基准。

| 新增信号 | 轮数／种子数 | 平均 ACC 差值（百分点） |
| --- | ---: | ---: |
| 共享私有近邻重叠 | 50／4 | −1.27 |
| 平移后的公共关系 | 50／4 | −0.09 |
| 居中公共关系 | 50／2 | −0.51 |
| 均衡公共软伪簇 | 50／2 | −0.21 |
| 加 64 个反向查询 | 50／4 | −0.74 |
| 跨端直接投票选正负例 | 100／4 | −0.02 |
| 本端提出候选、跨端重排 | 100／6 | +0.04 |

重排版的初始四种子 50 轮增加 0.87 个百分点，原四种子 100 轮增加 0.58 个百分点。两新种子 100 轮下降 1.04 个百分点。六种子 100 轮相对同算法本端近邻对照下降 0.50 个百分点。后续 300 轮指定种子 1501、1502 的结果见[正式配对归档](../outputs/mnist_anchored/results_full/)。

[原始运行归档、CSV 与校验](../outputs/mnist_anchored/research/) · [本轮探索代码快照](../experiments/relation_research/history/)

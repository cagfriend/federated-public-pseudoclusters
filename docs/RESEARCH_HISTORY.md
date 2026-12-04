# 历史研究索引

当前主方法是[自适应 KNN 公共共识](ADAPTIVE_KNN_CONSENSUS.md)，已有[四种子 300 轮对照](../outputs/mnist_adaptive_knn/results_300/)。原[单 8-bit 轮换方法](METHOD.md)及其[300 轮报告](../outputs/mnist_stateless_8bit/results_full/)继续提供。带 4-bit 固定边的[历史轮换实现](HISTORICAL_ROTATING_4BIT_METHOD.md)和[固定聚合 Anchored](HISTORICAL_ANCHORED_METHOD.md)保留方法说明与训练入口。

## 1. 原版 ESD、NormExp 和早期方法

| 方法或研究 | 实现与结果 |
| --- | --- |
| 原版 ESD 双通道蒸馏 | [原版完整说明](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/README.md) · [冻结方法文档](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/docs/METHOD.md) · [300 轮配对归档](../outputs/mnist_esd_distillation/results_full/) |
| NormExp、Hetero-SSFL 和 FedMKD | [验证入口](../experiments/relation_research/validated_distill.py) · [同轮次数据](../outputs/mnist_esd_distillation/results_full/curves.csv) · [预算内对照](../outputs/mnist_esd_distillation/results_full/budget_comparison.csv) |
| 早期稠密教师、公共伪簇三头与软教师 | [稠密教师](../outputs/mnist_dense_teacher/results_full/) · [公共伪簇三头](../outputs/mnist_pseudocluster_heads/results_full/) · [量化软教师](../outputs/mnist_soft_teacher/results_full/) |
| 优化器、支持度门控和读出诊断 | [原研究日志](../experiments/relation_research/RESEARCH_LOG.md) |

原版 ESD 在两个种子和 IID／Non-IID 四案例平均为 43.83%。与 Anchored 的配对仅使用 Dirichlet α=0.1 下的两个共同种子，原版对应平均 ACC 为 33.23%。

## 2. 历史压缩和排序策略

- `lossless` 使用 112 个候选并无损压缩量化报文，`lossless56` 使用 56 个候选。
- 近邻排序支持客户端自己选正负例和跨端投票重排两种方式。
- [历史训练入口](../experiments/relation_research/compression_study.py) · [代码快照](../experiments/relation_research/history/) · [早期优化实现索引](RECENT_OPTIMIZATION.md)

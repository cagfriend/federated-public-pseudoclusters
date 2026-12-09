# 历史研究索引

当前主方法为 **[Adaptive-K 自适应簇数协议（`unknown_k_baseline.py`，`{15,20,25}` 窗口 + `≥0.7 max` 谱间隙峰 + `pub_lr=1e-4` + 零通信公共池重建锚定）](UNKNOWN_K_BASELINE.md)**，已知 $K$ 参照方法 **[稳健化最近中心 Adaptive Consensus v2（`consensus_anchor_adaptive_v2_nearest`）](ADAPTIVE_KNN_CONSENSUS.md)** 完整保留；两者在统一解耦评估口径下的三场景 300 轮配对归档见 [outputs/mnist_v2_decoupled_lr1e4/results_300/](../outputs/mnist_v2_decoupled_lr1e4/results_300/README.md)。此前各阶段（均采用旧 `legacy_private` 评估口径）的文档、代码入口与归档继续完整保留：

- **旧口径最近中心 vs 等容分配对照（`pub_lr=1e-3`）**：[outputs/mnist_v2_public_capacity/results_300/](../outputs/mnist_v2_public_capacity/results_300/README.md)。
- **历史等容 v2 四种子对照（原 Anchor、固定 kNN、等容 v2 与外部基线）**：[outputs/mnist_adaptive_consensus_v2/results_full/](../outputs/mnist_adaptive_consensus_v2/results_full/)。

- **上一代自适应雏形（`consensus_anchor_adaptive` v1）**：[50 轮消融与 300 轮双 KNN 归档](../outputs/mnist_adaptive_knn/results_300/README.md) · [50 轮明细](../outputs/mnist_adaptive_knn/results_50/README.md)。
- **原单 8-bit 无状态轮换协议（`anchored_stateless` / `pairgraph_local_stateless`）**：[METHOD.md](METHOD.md) · [300 轮 1501/1502 归档](../outputs/mnist_stateless_8bit/results_full/) · [stateless_8bit_study.py](../experiments/relation_research/stateless_8bit_study.py)。
- **历史 4-bit 固定边轮换版与外部基线原始参考**：[HISTORICAL_ROTATING_4BIT_METHOD.md](HISTORICAL_ROTATING_4BIT_METHOD.md) · [ROTATING_COMPARISON.md](ROTATING_COMPARISON.md) · [2 种子外部基线参考](../outputs/mnist_reference_baselines/results_300/README.md) · [历史固定聚合 Anchored](HISTORICAL_ANCHORED_METHOD.md)。

## 1. 原版 ESD、NormExp 和早期方法

| 方法或研究 | 实现与结果 |
| --- | --- |
| 原版 ESD 双通道蒸馏 | [原版完整说明](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/README.md) · [冻结方法文档](https://github.com/cagfriend/federated-public-pseudoclusters/blob/0151a38a24ede577090358cc2001c59f67052a33/docs/METHOD.md) · [300 轮配对归档](../outputs/mnist_esd_distillation/results_full/) |
| NormExp、Hetero-SSFL 和 FedMKD | [验证入口](../experiments/relation_research/validated_distill.py) · [同轮次数据](../outputs/mnist_esd_distillation/results_full/curves.csv) · [预算内对照](../outputs/mnist_esd_distillation/results_full/budget_comparison.csv) |
| 早期稠密教师、公共伪簇三头与软教师 | [稠密教师](../outputs/mnist_dense_teacher/results_full/) · [公共伪簇三头](../outputs/mnist_pseudocluster_heads/results_full/) · [量化软教师](../outputs/mnist_soft_teacher/results_full/) |
| 优化器、支持度门控和读出诊断 | [原研究日志](../experiments/relation_research/RESEARCH_LOG.md) |

原版 ESD 在两个种子和 IID／Non-IID 四案例平均为 43.83%。与 Anchored 的配对仅使用 Dirichlet $`\alpha=0.1`$ 下的两个共同种子，原版对应平均 ACC 为 33.23%。

## 2. 历史压缩和排序策略

- `lossless` 使用 112 个候选并无损压缩量化报文，`lossless56` 使用 56 个候选。
- 近邻排序支持客户端自己选正负例和跨端投票重排两种方式。
- [历史训练入口](../experiments/relation_research/compression_study.py) · [代码快照](../experiments/relation_research/history/) · [早期优化实现索引](RECENT_OPTIMIZATION.md)

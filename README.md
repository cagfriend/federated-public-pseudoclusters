# 自适应公共共识锚定的异构联邦关系蒸馏

本仓库研究无标签联邦聚类。六个客户端分别持有异宽编码器和不同数量的私有样本，使用共享公共图像传递关系教师。协调端每 10 轮轮换，协议按应用层实际字节计量。

**已知簇数的主方法是 Adaptive Consensus v2（最近中心分配）**，实现名为 `consensus_anchor_adaptive_v2_nearest`。协调端使用留一加权互近邻共识图，做行归一化谱嵌入和普通 KMeans。每张公共图由其最近的中心决定归属，簇大小由公共嵌入决定。旧等容配置在每簇分配 51 或 52 张公共图，构成这次的配对对照。 [方法与公式](docs/ADAPTIVE_KNN_CONSENSUS.md) · [训练入口](experiments/public_consensus_kmeans/consensus_study.py)

## 方法

1. 每轮各端执行私有重建，并上传量化余弦、公共样本软归属和五视图 Top‑8 邻居索引。每 5 轮，协调端复用邻居索引生成公共划分，用原有 `kind=11` 报文下发 512 个簇编号。
2. 客户端比较私有和公共样本在同一组本地公共原型上的占用分布。全变差低于 0.25 时使用独立私有 KMeans，否则用公共标签初始化本地原型并做五步锚定 EM，锚定权重为 0.25。
3. 协调端从现有报文构造固定边共簇目标、双通道关系教师和跨端重排三元组。各端用固定边损失、关系 KL 和排序损失更新编码器。 [无状态单 8-bit 协议](docs/METHOD.md)

## 300 轮配对结果

MNIST 公共池含 512 张图，测试集含 2,000 张图，已知 $K=10$。六端的编码器宽度为 128 或 256，私有容量为 250、500 或 750 张。两个方法在每个场景和种子下使用相同的数据、初始化和训练日程。长尾场景采用 Dirichlet α=0.1 的私有划分。下表为种子 1501 和 1502 的均值，1 MB = 1,000,000 字节。公共 ARI 来自最后一次公共划分刷新（第 296 轮），客户端指标来自第 300 轮。

| 场景 | 公共分配 | 平均 ACC | 平均最差端 ACC | 公共 ARI | 网络总 MB |
| --- | --- | ---: | ---: | ---: | ---: |
| IID 随机池 | 等容 | 54.53% | 52.73% | 0.349 | 77.87 |
| IID 随机池 | 最近中心 | 54.53% | 52.73% | 0.385 | 77.87 |
| Dirichlet 0.1 随机池 | 等容 | 39.43% | 30.63% | 0.278 | 77.87 |
| Dirichlet 0.1 随机池 | 最近中心 | 38.66% | 28.73% | 0.319 | 78.91 |
| Dirichlet 0.1 长尾池 | 等容 | 35.48% | 29.95% | 0.212 | 76.46 |
| Dirichlet 0.1 长尾池 | 最近中心 | 37.33% | 28.93% | 0.360 | 78.10 |

- IID 的覆盖率门控全部回退到私有 KMeans，两种分配的末轮编码器逐种子一致。
- Dirichlet 0.1 随机池的平均 ACC 下降 0.76 个百分点，两个种子的最差端均下降 1.90 个百分点。
- 长尾池两种子的平均 ACC 分别提高 1.08 和 2.62 个百分点。最差端分别变化 +1.45 和 −3.50 个百分点。
- 两种分配具有相同的报文类型和数量，通信上界均为 108,236,096 B。实际字节差异来自量化数组的压缩后大小。

[配对结果、逐轮曲线和原始轨迹](outputs/mnist_v2_public_capacity/results_300/README.md) · [原等容 v2 的四种子与外部基线归档](outputs/mnist_adaptive_consensus_v2/results_full/README.md)

## 簇数未知的设置

[未知簇数基线 A](docs/UNKNOWN_K_BASELINE.md) 在第 5 轮综合前三次谱间隙估计一个公共簇数，并固定之后使用的公共划分。其三场景对照表中的已知 K 对照使用旧等容 v2。 [未知簇数实验归档](outputs/unknown_k_baseline_a/summary_300.csv)

## 复现

PowerShell 下使用包含 `MNIST/raw` 的数据目录。启动脚本默认运行这两个方法、三个场景、两个种子和 300 轮。中断后用相同参数和 `-Resume` 恢复。

```powershell
./Start-AdaptiveConsensus300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> -Output <EMPTY_DIR>
```

模块入口默认运行最近中心 v2。通过 `--methods consensus_anchor_adaptive_v2` 可复现旧等容版本。

```powershell
python -B -m experiments.public_consensus_kmeans.consensus_study --data-dir <MNIST_DATA_ROOT> --output <EMPTY_DIR> --rounds 300 --seeds 1501,1502 --partitions iid,dirichlet_0.1,long_tail
```

[历史研究索引](docs/RESEARCH_HISTORY.md) · [历史对照的预算口径](docs/BASELINE_ANALYSIS.md)

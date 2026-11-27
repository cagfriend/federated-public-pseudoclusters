# 联邦公共伪簇与异构跨端关系蒸馏（MNIST）

本仓库研究共享无标签公共图时，异宽、异容量客户端如何在每条 300 轮轨迹的 120 MB 应用层预算内交换聚类知识。当前主方法为 **本端近邻候选约束的跨端关系蒸馏（`anchored`）**。它保留完整 112 候选的 ESD 双通道教师，通过无损报文压缩节省字节，并加入由跨端近邻图指导的排序损失。

- **强 Non-IID 长程配对**（Dirichlet α=0.1，种子 1501、1502）第 300 轮平均 ACC **34.24%**，比原版 ESD 高 **1.01 个百分点**。平均最差端 **29.58%**，比原版高 **2.33 个百分点**。平均应用层通信 **80.48 MB**，比原版少 **14.8%**。每条 300 轮轨迹的严格上界为 **108,707,510 B**。
- **已知边界**：平均 ACC 低于 Self 和 Hetero-SSFL。在两个新种子 1515、1516 的 100 轮复核中，平均 ACC 比 Lossless 低 **1.04 个百分点**。现有 300 轮匹配结果支持强 Non-IID 下的通信与精度折中。排序损失和额外重排各自的长程贡献需要同算法本端排序对照。

[完整方法](docs/METHOD.md) · [正式长程结果](outputs/mnist_anchored/results_full/) · [历史研究索引](docs/RESEARCH_HISTORY.md)

---

## 一、实验场景与统一评估口径

| 项目 | 设置 |
| --- | --- |
| 数据集与公共集 | MNIST，28×28 灰度图展平并归一化。共享 512 张无标签公共图，测试集 2,000 张，聚类数 10 |
| 客户端 | 6 个 CPU 客户端，编码器隐藏宽度 128 或 256，私有样本数分别为 250、500、750、250、500、750 |
| 主结果 | 容量约束的 Dirichlet α=0.1，1501 和 1502，各 300 轮 |
| 评估 | 在各端私有特征上拟合 KMeans，再预测公共评估测试集。报告 Hungarian ACC、NMI、ARI 和最差端 ACC。标签仅用于评价 |
| 通信 | 端 0 兼任聚合者，合计其余五端发送与接收的应用层报文头和载荷。共享数据预置、网络栈和重传在统计边界之外 |

## 二、当前主方法

1. **初始化和私有训练。** 每端初始化自身编码器、解码器、原生头和 EMA 键编码器。每轮先完成一轮私有重建训练。原生头学习固定的初始私有伪标签，其梯度在编码器处截断。
2. **双通道教师。** 每轮对 256 个公共查询构造各 112 个轮换候选。上传量化余弦矩阵和公共图的私有 KMeans 软归属。聚合端排除学生自身，分通道平均指数证据、归一化，再等权混合。固定边 4-bit 协议继续为软对比损失提供目标。
3. **构造近邻图。** 每端对原图和四个一像素平移视图提取特征，融合后为 512 张公共图各取 8 个近邻，上传按秩排列的公共样本编号。
4. **本端提出候选并由跨端图重排。** 每端按本端图投票为每个查询提出前三个正例候选。聚合端加上其他五端的平均票分，只在这三个候选内重选正例，再从原 112 个候选中选取低票负例。每端收到相应的正负公共样本编号。
5. **公开更新。** 学生沿用固定边软对比损失和双通道 KL 蒸馏，再加入权重 0.25、间隔 0.10 的余弦排序损失。公开更新仍为每轮 4 步 Adam，键编码器以 0.99 的动量更新。稠密报文和编号报文逐包采用 DEFLATE 或原始字节中的较短者。

[核心训练](experiments/relation_research/qflesd_ablation.py) · [近邻图和重排](experiments/relation_research/pair_graph_teacher.py) · [无损报文](experiments/relation_research/dense_wire.py)

## 三、已完成的 300 轮结果

下表按两个共同种子等权平均，通信为单条六端轨迹的累计应用层字节，1 MB = 1,000,000 B。

| 方法 | 平均 ACC | 平均最差端 ACC | 通信 |
| --- | ---: | ---: | ---: |
| **Anchored** | **34.24%** | **29.58%** | **80.48 MB** |
| 原版 ESD | 33.23% | 27.25% | 94.46 MB |
| NormExp | 33.65% | 28.63% | 94.46 MB |
| Self | 34.78% | 22.13% | 0 MB |
| Hetero-SSFL | 35.22% | 28.20% | 148.01 MB |
| FedMKD | 32.28% | 18.65% | 2,138.78 MB |

| 种子 | 原版 ESD 平均 / 最差端 | Anchored 平均 / 最差端 | Anchored 字节 |
| --- | ---: | ---: | ---: |
| 1501 | 35.31% / 29.00% | 35.10% / 29.95% | 79,139,015 |
| 1502 | 31.15% / 25.50% | 33.38% / 29.20% | 81,821,629 |

在 120 MB 内的最后一次归档评估，Hetero-SSFL 第 243 轮 ACC 为 36.43%，FedMKD 第 16 轮为 32.48%。按新方法的实际字节逐种子匹配，Hetero-SSFL 第 160 轮以 79.09 MB 达到 36.60%，原版 ESD 和 NormExp 第 250 轮分别为 34.05% 和 34.20%。这些是历史检查点，各方法的轮数和实际字节随检查点变化。

四种子补充长程轨迹的平均 ACC 为 34.77%，平均最差端为 31.40%，通信为 79.42 MB。额外的 1513、1514 没有对应的 GitHub 旧长程轨迹，因此这些结果作为补充观察。[正式配对表](outputs/mnist_anchored/results_full/github_comparison.csv) · [短程与补充实验](outputs/mnist_anchored/research/)

## 四、历史研究

原版 ESD、NormExp、早期稠密双教师和公共伪簇方法继续保留原有代码、结果及研究记录。Lossless 与原版 ESD 使用相同的量化教师，100 轮四种子降低 22.49% 通信且评估逐点一致。Lossless56 的相应字节节省为 57.92%，平均 ACC 提高 0.22 个百分点，逐种子存在退化。[历史研究索引](docs/RESEARCH_HISTORY.md)

## 五、复现与运行

复现环境为 Python 3.12.7、PyTorch 2.7.1、NumPy 1.26.4、scikit-learn 1.5.1、torchvision 0.22.1。将 `<MNIST_DATA_ROOT>` 改为包含 `MNIST/raw` 的父目录，首次运行选择空输出目录。

```powershell
python -B -m experiments.relation_research.compression_study `
  --modes anchored --reference anchored --rounds 50 --jobs 4 `
  --seeds '1501,1502' --data-dir '<MNIST_DATA_ROOT>' `
  --output outputs/mnist_anchored_new_short
```

```powershell
python -B -m experiments.relation_research.compression_study `
  --modes anchored --reference anchored --rounds 300 --allow-full --jobs 4 `
  --seeds '1501,1502' --data-dir '<MNIST_DATA_ROOT>' `
  --github-baseline outputs/mnist_anchored/github_baseline `
  --output outputs/mnist_anchored_new_300
```

中断后以同一命令添加 `--resume`。长程输出包含 `curves.csv`、`summary.csv`、`budget_comparison.csv`、`github_comparison.csv`、逐端轨迹和完成校验记录。

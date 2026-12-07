# 覆盖率自适应公共共识锚定的异构联邦关系蒸馏（Adaptive Consensus v2）

本仓库研究**无真实标签、模型宽度（128 / 256）与样本容量（250 / 500 / 750）双重异构、无固定中心服务器（临时聚合节点每 10 轮轮换）**条件下，如何在每条 300 轮轨迹严格满足 `< 120 MB` 应用层通信上限内完成高效无监督联邦聚类。

当前**主方法**为 **`consensus_anchor_adaptive_v2`**（**基于留一一致性互近邻图谱聚类与覆盖率自适应的公共共识锚定协议**，默认入口 [consensus_study.py](experiments/public_consensus_kmeans/consensus_study.py)）。它在原无状态单 8-bit 轮换协议基础上**不增加任何上行通信字节、不共享私有数据或模型参数**：
- **在 IID 上**：所有均衡客户端自动通过本地覆盖率检查回退至独立私有 KMeans（1,440/1,440 次重设 **0 次误触发**），4 颗种子末轮编码器权重与原 Anchor `anchored_stateless` **逐 bit 完全一致（50.72%）**，彻底消除了固定开全局 KNN 共识带来的“回音室锁死”退化（48.47%）；
- **在强 Non-IID（Dirichlet $`\alpha=0.1`$）上**：通过协调器侧无超参去噪共识图与 NJW 平衡谱划分，帮助缺类端在各自异构特征空间（128 / 256 维）中完成跨端语义对齐。4 种子均值 ACC 从原 Anchor 的 **32.48%** 跃升至 **39.63%（+7.14 pp）**、最差客户端均值从 **28.06%** 升至 **32.53%（+4.46 pp）**，且无论按**同 300 轮**还是**同字节预算（约 77–78 MB）**口径，均全面胜出固定 kNN 与所有外部基线。

[主方法原理与公式详解](docs/ADAPTIVE_KNN_CONSENSUS.md) · [4 种子 300 轮完整归档](outputs/mnist_adaptive_consensus_v2/results_full/README.md) · [底层单 8-bit 协议推导](docs/METHOD.md) · [基线机制分析](docs/BASELINE_ANALYSIS.md) · [历史研究索引](docs/RESEARCH_HISTORY.md)

## 簇数设定

| 训练时的设定 | 仓库方法 | 核心步骤 |
| --- | --- | --- |
| 已知簇数 | **Adaptive Consensus v2** · [实现](experiments/public_consensus_kmeans/consensus_study.py) | 使用给定的 $K$，每 5 轮更新均衡公共划分，各端通过 TV 覆盖率门控拟合原型，优化固定边、双通道 KL 和排序三项损失 |
| 未知簇数 | **基线 A** · [方法与复现](docs/UNKNOWN_K_BASELINE.md) · [实现](experiments/public_consensus_kmeans/unknown_k_baseline.py) | 第 5 轮综合前三次谱间隙估计一个公共 $K$，固定公共划分，各端每 5 轮重拟合原型并做关系 KL 蒸馏 |

在种子 1501、1502 的 IID、Dirichlet α=0.1 和长尾公共池三场景 300 轮对照中，A 的等权平均 ACC、平均最差端和通信为 **40.77% / 33.73% / 65.93 MB**，v2 为 **43.15% / 37.77% / 77.40 MB**。主表统一以 $K=10$ 读出衡量表征，A 的估计簇数与对应读出 ARI 另列。 [逐种子结果](outputs/unknown_k_baseline_a/summary_300.csv) · [实验设置和局限](docs/UNKNOWN_K_BASELINE.md#3-关键实验)

---

## 一、主方法说明：为什么有效、每步做什么

场景：6 个 CPU 客户端 $`c \in \{0,\dots,5\}`$，编码器隐藏宽度 `[128, 128, 128, 256, 256, 256]`，私有样本量 `[250, 500, 750, 250, 500, 750]`；共享 512 张有序无标签公共 MNIST 图、独立测试集 2,000 张、原型数 $`K=10`$；种子 `1501..1504` 覆盖 IID 与容量约束 Dirichlet $`\alpha=0.1`$。**训练全程不使用标签**，标签仅用于数据划分与事后评估。

### 1. 基础底座：无状态单 8-bit 轮换蒸馏
- **无状态临时聚合者**：$`a_t = \lfloor(t-1)/10\rfloor \bmod 6`$，每端在 300 轮中轮流聚合 50 轮、共 29 次切主；协议无跨轮差分状态，换主 **0 状态迁移、0 重建链字节**（仅计切主通知与 8 B ACK，29 次共 11,990 B）。
- **私有训练与单次 8-bit 上传**：每轮各端以 `Adam(enc+dec, lr=1e-3)` 优化像素 MSE 重建，原生头以截断梯度的特征监督固定初始伪标签；每轮非聚合端仅上传一次 `256×112` 8-bit 余弦矩阵、`512×10` 8-bit 软归属矩阵与 `512×8` 五视图近邻编号（`kind=8`），聚合节点从中同时派生双通道 ESD 教师（$`\tau=0.1`$）、固定 256 边平均共簇目标（`kind=10`, ≤272 B）和 Top-3 跨端重排三元组（`kind=9`），完成 4 步 `Adam(enc, lr=1e-3)` + `0.99` EMA 公开蒸馏。

### 2. 主方法核心升级（每 5 轮重设，$`t \equiv 1 \pmod 5`$）

1. **零额外上行的去噪公共共识（协调器侧）**：  
   原方法 `anchored_stateless` 在 Non-IID 下独立跑私有 KMeans 导致跨端簇语义错位；而固定 `consensus_anchor_knn` 直接等权汇总 6 端 `PairGraph`（`kind=8`）近邻投票，容易被仅含单一主导类的极偏斜小客户端（`N=250`）表征坍缩和虚假高入度 hub 边污染。  
   主方法 `consensus_anchor_adaptive_v2` 直接复用已上传的 6 份 `512×8` 公共近邻图 $`G_c`$（**0 新增上行字节**）：
   - 先构造单端对称投票阵 $`M_c^{\mathrm{sym}}`$、严格**双向互近邻矩阵** $`M_c^{\mathrm{mut}}`$ 与无向支持阵 $`B_c`$；
   - 按**留一跨端余弦一致性（LOO）**的平方赋予每端权重 $`w_c \propto \max(0, \cos(\mathrm{vec}(M_c^{\mathrm{sym}}), \sum_{j\neq c}\mathrm{vec}(M_j^{\mathrm{sym}})))^2`$，自动抑制退化端；
   - 仅保留至少获得 2 端共同支持的对称边 $`\mathbf{1}[\sum_j B_j \ge 2]`$ 与互近邻边融合，加入 $`10^{-4}`$ 连通桥得到亲和图，再经 **NJW 行归一化谱嵌入** + 精确等容匈牙利划分生成公共共识标签 $`y^{\mathrm{pub}} \in \{0,\dots,9\}^{512}`$，通过 `kind=11` 下发（300 轮累计下行均值仅 **83.7 KB**，严格通信上界 **108.24 MB < 120 MB**）。

2. **局部覆盖率全变差自校准回退与异构 EM（客户端侧）**：  
   客户端 $`c`$ 在自己独立的 128 维或 256 维特征空间内按 $`y^{\mathrm{pub}}`$ 计算 10 个公共原型 $`\mu_{c,k}^{\mathrm{pub}}`$，分别统计私有样本和公共样本指派到公共原型后的占用分布 $`p_c^{\mathrm{priv}}, p_c^{\mathrm{pub}}`$，计算全变差距离 $`d_c = \frac{1}{2}\sum_{k=0}^{9}|p_{c,k}^{\mathrm{priv}} - p_{c,k}^{\mathrm{pub}}|`$：
   - **$`d_c < 0.25`$（均衡 / IID 端）**：局部覆盖完整，**自动回退原私有 KMeans**，避免被固定公共分割锁死；
   - **$`d_c \ge 0.25`$（缺类 / 偏斜 Non-IID 端）**：以公共原型初始化并运行 5 步**公共锚定 EM**（固定锚定权重 $`w=0.25`$），本地拥有的类别随私有特征精细化更新，本地缺失的类别稳定锚定在跨端对齐的公共原型上，从而让各端输出的 `512×10` 软归属拥有对齐的跨端语义。

完整数学公式与上界推导见 [docs/ADAPTIVE_KNN_CONSENSUS.md](docs/ADAPTIVE_KNN_CONSENSUS.md) 与 [docs/METHOD.md](docs/METHOD.md)。

---

## 二、300 轮严格配对对照结果（4 种子 `1501..1504` 均值）

本主表严格只保留四组核心对照：**原 Anchor（`anchored_stateless`）**、**固定共识（`consensus_anchor_knn`, `w=0.25`）**、**新主方法（`consensus_anchor_adaptive_v2`, `w=0.25, th=0.25`）**，以及**同场景外部方法（`Hetero-SSFL_rotating`、`Hetero-SSFL_fixed`、`FedMKD_fixed`）**。所有 48 条轨迹均在 `Python 3.12.7 + PyTorch 2.7.1+cu118 + NumPy 1.26.4` 下严格共享数据划分、初始模型与评估调度运行并校验通过（`1 MB = 1,000,000 B`）。

### 1. 同 300 轮：强 Non-IID（Dirichlet $`\alpha=0.1`$）

| 方法 | 平均 ACC | 平均最差端 ACC | 平均 NMI | 平均 ARI | 网络总 MB | 单端累计峰值 MB | 最大单轮峰值 KB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`consensus_anchor_adaptive_v2`（主方法）** | **39.63%** | **32.53%** | **0.363** | **0.236** | **78.16** | **26.13** | 278.6 |
| `consensus_anchor_knn`（固定共识，w=0.25） | 37.33% | 30.38% | 0.352 | 0.213 | 79.20 | 26.48 | **276.4** |
| `anchored_stateless`（原 Anchor） | 32.48% | 28.06% | 0.299 | 0.188 | 80.06 | 26.79 | 287.5 |
| `Hetero-SSFL_rotating`（外部轮换） | 33.70% | 28.70% | 0.309 | 0.183 | 178.44 | 59.78 | 1,541.3 |
| `Hetero-SSFL_fixed`（外部固定） | 33.70% | 28.70% | 0.309 | 0.183 | 148.01 | 148.01 | 820.3 |
| `FedMKD_fixed`（外部固定） | 31.69% | 19.38% | 0.289 | 0.156 | 2,138.78 | 2,138.78 | 7,129.3 |

相对对照方法净收益：
- 相比 **原 `anchored_stateless`**：平均 ACC **+7.14 pp**，最差端 **+4.46 pp**，网络总流量降低 **2.38%**；
- 相比 **固定 `consensus_anchor_knn`**：平均 ACC **+2.29 pp**，最差端 **+2.15 pp**，网络总流量再降 **1.32%**；
- 相比 **外部轮换 `Hetero-SSFL_rotating`**：平均 ACC **+5.93 pp**，最差端 **+3.82 pp**，总字节 **−56.20%**、单端累计峰值 **−56.29%**、单轮峰值 **−81.93%**；
- 相比 **外部固定 `FedMKD_fixed`**：平均 ACC **+7.94 pp**，最差端 **+13.15 pp**，总字节 **−96.35%**、单端累计峰值 **−98.78%**。

### 2. 同 300 轮：IID

| 方法 | 平均 ACC | 平均最差端 ACC | 平均 NMI | 平均 ARI | 网络总 MB | 单端累计峰值 MB | 最大单轮峰值 KB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`consensus_anchor_adaptive_v2`（主方法）** | **50.72%** | **49.01%** | **0.487** | **0.354** | 77.34 | 25.88 | 279.4 |
| `anchored_stateless`（原 Anchor） | **50.72%** | **49.01%** | **0.487** | **0.354** | **77.26** | **25.85** | **278.0** |
| `consensus_anchor_knn`（固定共识，w=0.25） | 48.47% | 46.25% | 0.460 | 0.328 | 81.07 | 27.10 | 278.7 |
| `Hetero-SSFL_rotating`（外部轮换） | 40.70% | 36.88% | 0.354 | 0.232 | 178.44 | 59.78 | 1,541.3 |
| `Hetero-SSFL_fixed`（外部固定） | 40.70% | 36.88% | 0.354 | 0.232 | 148.01 | 148.01 | 820.3 |
| `FedMKD_fixed`（外部固定） | 47.57% | 42.33% | 0.423 | 0.290 | 2,138.78 | 2,138.78 | 7,129.3 |

IID 全部 4 颗种子共 1,440 次重设中，主方法 `coverage_tv` 始终在 `0.0340–0.2086 < 0.25` 之间，**0 次误触发**，末轮编码器 `SHA-256` 与 `anchored_stateless` **逐 bit 一致**（仅多 83.69 KB/300 轮公共标签广播，即 +0.11%）；同时相对固定 kNN 提升 **+2.26 pp**，相对外部 `Hetero-SSFL_rotating` 高出 **+10.02 pp**（最差端 **+12.14 pp**）且总字节 **−56.66%**。

### 3. 等字节预算口径（约 77–78 MB）

对比相同字节预算（约 76.9–78.2 MB）下截取早停第 130 轮的外部轮换基线 `Hetero-SSFL_rotating`（4 种子均值）：

| 划分 | 方法与停靠轮次 | 网络总字节 | 平均 ACC | 平均最差端 ACC |
| :--- | :--- | ---: | ---: | ---: |
| **Non-IID** | **`consensus_anchor_adaptive_v2`（300 轮）** | **78.16 MB** | **39.63%** | **32.53%** |
| Non-IID | `Hetero-SSFL_rotating`（130 轮） | 76.91 MB | 35.75% | 30.12% |
| Non-IID | `anchored_stateless`（300 轮） | 80.06 MB | 32.48% | 28.06% |
| **IID** | **`consensus_anchor_adaptive_v2`（300 轮）** | **77.34 MB** | **50.72%** | **49.01%** |
| IID | `Hetero-SSFL_rotating`（130 轮） | 76.91 MB | 38.75% | 34.20% |

原 `anchored_stateless` 在同字节预算下曾输给早停 `Hetero-SSFL`，而主方法 `adaptive_v2` 在**同 300 轮**与**同字节预算**两种严谨口径下已全面胜出。

### 4. 四种子逐案例明细（ACC / 最差端 ACC）

| 案例 | `adaptive_v2`（主方法） | 固定 `knn` | 原 `anchored_stateless` | `Hetero-SSFL_rotating` | `FedMKD_fixed` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1501 IID` | **58.72% / 57.15%** | 46.41% / 45.85% | **58.72% / 57.15%** | 45.05% / 42.00% | 47.98% / 43.40% |
| `1502 IID` | **50.35% / 48.30%** | 49.59% / 47.10% | **50.35% / 48.30%** | 45.20% / 42.35% | 49.43% / 44.30% |
| `1503 IID` | 46.76% / **45.85%** | **48.63%** / 44.75% | 46.76% / **45.85%** | 37.62% / 33.10% | 46.57% / 39.55% |
| `1504 IID` | 47.07% / 44.75% | **49.23% / 47.30%** | 47.07% / 44.75% | 34.92% / 30.05% | 46.30% / 42.05% |
| `1501 Dir-0.1` | 40.34% / 29.80% | **41.34% / 32.10%** | 35.33% / 29.40% | 36.96% / 31.45% | 32.14% / 20.15% |
| `1502 Dir-0.1` | **38.51% / 31.45%** | 36.21% / 27.65% | 31.48% / 26.50% | 33.47% / 24.95% | 32.42% / 17.15% |
| `1503 Dir-0.1` | **36.08% / 30.55%** | 33.67% / 27.40% | 25.42% / 22.60% | 29.60% / 25.90% | 30.15% / 13.85% |
| `1504 Dir-0.1` | **43.57% / 38.30%** | 38.12% / 34.35% | 37.69% / 33.75% | 34.76% / 32.50% | 32.02% / 26.35% |

![Adaptive Consensus v2 与原 Anchor、固定 kNN 及外部方法 300 轮对比曲线](outputs/mnist_adaptive_consensus_v2/results_full/comparison_curves.png)

---

## 三、复现、校验与适用边界

环境：`Python 3.12.7`、`PyTorch 2.7.1+cu118`、`NumPy 1.26.4`、`torchvision 0.22.1`、`scikit-learn 1.5.1`。

### 1. 运行离线单元测试（无需下载 MNIST）

```powershell
pytest experiments/public_consensus_kmeans/test_consensus_study.py experiments/relation_research/test_stateless_8bit.py experiments/relation_research/test_rotating_comparison.py -q --import-mode=importlib
```

### 2. 运行 300 轮四种子主对照

```powershell
./Start-AdaptiveConsensus300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> [-Output <EMPTY_DIR>] [-Resume]
```

或直接调用入口模块：

```powershell
python -B -m experiments.public_consensus_kmeans.consensus_study `
  --rounds 300 --jobs 4 --rotation-period 10 --global-period 5 `
  --anchor-weight 0.25 --coverage-threshold 0.25 `
  --seeds 1501,1502,1503,1504 --partitions iid,dirichlet_0.1 `
  --methods anchored_stateless,consensus_anchor_knn,consensus_anchor_adaptive_v2 `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_OUTPUT_DIR>
```

### 3. 归档校验与重绘图（不解压、不启动训练）

```powershell
python -B -m experiments.relation_research.verify_adaptive_archive --results outputs/mnist_adaptive_consensus_v2/results_full
python -B -m experiments.relation_research.plot_adaptive_comparison --results outputs/mnist_adaptive_consensus_v2/results_full --external-curves outputs/mnist_adaptive_consensus_v2/results_full/external_curves.csv
```

### 4. 适用范围与证据边界

- **无标签数据适用性**：本地覆盖率门控（$`d_c`$）、留一一致性加权及谱聚类全流程不读取真实类别标签；迁移到非 28×28 图像模态时，只需将五视图 1 像素平移替换为该模态的轻量扰动或原特征近邻图，并设定目标原型数 $`K`$。
- **实验范围说明**：实证覆盖 MNIST、单层异宽 MLP（128 / 256）、4 颗种子（`1501..1504`）及同步可靠内存模拟；轮换 `Hetero-SSFL` 按全核迁移计费，若改为按需核块迁移其流量会下降。不据此超出当前实验范围宣称跨数据集统计显著性或真实故障容错验证。

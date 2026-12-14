# 自适应簇数公共共识锚定的异构联邦关系蒸馏

本仓库研究**无需先验簇数 $K$、无标签、模型结构异构与样本容量异构（250 / 500 / 750）**下的联邦聚类。六个客户端利用共享的 512 张无标签公共图像传递关系教师，协调端每 10 轮轮换，通信量按应用层实际序列化字节计量（严格上界 `< 120 MB`）。

- **当前主方法（自适应簇数）**：**Adaptive-K 公共共识锚定协议**，无需预先给定 $K$，包含两套主干入口：
  - **双档异构卷积 + 本地自监督（推荐，`Conv2` + `L4_simclr_vicreg`）**：入口为 [adaptive_k_conv_ssl.py](experiments/public_consensus_kmeans/adaptive_k_conv_ssl.py)（支持 CUDA/CPU）。小端 `16-32, d=32` / 大端 `24-48, d=64`，本地采用强几何增强 SimCLR + `0.5 * VICReg(var+cov)`，联邦阶段采用 `Top-5` 互近邻（`0.75`）+ Ward 谱层次划分（`W={40,45,50}`）、余弦退火蒸馏 `2.5e-4 -> 1.25e-5` 与温和共簇权重 `co_weight=0.25`，150 轮在三场景全胜 `Local` 与同本地 `Hetero-L4-CKA`，通信 `< 32 MB`。
  - **浅层异构单层 MLP（历史主干对照，`128 / 256`）**：入口为 [unknown_k_baseline.py](experiments/public_consensus_kmeans/unknown_k_baseline.py)（[方法与公式](docs/UNKNOWN_K_BASELINE.md)），300 轮在表征聚类与终端原型交付上均追平甚至反超已知 $K=10$ 方法，且通信更低。
- **固定 $K$ 参照方法（完整保留）**：**Adaptive Consensus v2（最近中心分配）**，入口为 [consensus_study.py](experiments/public_consensus_kmeans/consensus_study.py)（[方法与公式](docs/ADAPTIVE_KNN_CONSENSUS.md)），作为已知 $K=10$ 的配对对照保留。

## 主方法流程（Adaptive-K 协议）

1. **本地表征锚定（0 新增通信）**：每轮各端在私有数据上完成本地更新后，顺带利用本地已有的 512 张无标签公共图做本地自监督/重建锚定，防止强 Non-IID 缺类小端在缺失类别方向上发生编码器偏斜。
2. **$K$-free 几何热身与稳健选 $K$（第 1–25 轮）**：
   - 第 1–24 轮在不依赖 $K$ 的前提下，以 `Adam(lr=1e-4)` 进行纯几何余弦通道关系 KL 蒸馏，先让各端特征稳定收敛；
   - 第 `15, 20, 25` 轮各端上报 Top‑8 公共近邻图，协调端构造留一跨端一致性加权的互近邻共识图并计算归一化拉普拉斯前 17 个特征值；
   - 第 25 轮在 $k \in \{2,\dots,16\}$ 中取三轮谱间隙中位数满足 $\tilde{g}(k) \ge 0.7 \max_j \tilde{g}(j)$ 的**最大 $k$**（避免粗粒度早停），在行归一化前 $k$ 维谱嵌入上跑普通 KMeans 得到公共划分并一次性广播给各端。
3. **公共锚定原型与去背景共簇调制蒸馏（第 25–300 轮）**：
   - 从第 25 轮起每 5 轮各端在异构特征空间内以公共簇均值为起点做 5 步锚定 EM 更新（公共先验权重 `0.25`），保留全部 $\hat{K}$ 个原型；
   - 每轮各端上报量化余弦与 $512\times \hat{K}$ 软归属；协调端计算去背景共簇分数 $(q_{c,u}^\top q_{c,v}-b_c)/(1-b_c)$ 并以留一方式构造乘法调制教师 `geom × (1 + 平均共簇分数)`，各端以 `Adam(lr=1e-4)` 做单项关系 KL 蒸馏。

## 评估口径（两项核心指标）

原单端纯私有拟合 `fit(private[c]) -> predict(test)` 在 `dirichlet_0.1` 下因单端缺失 5–7 个类而存在 **55%–64% 的理论硬上限**。仓库主表统一采用文献标准的两项核心指标（其余诊断与历史指标完整保留在对应归档 CSV 中，主表暂不展示）：

1. **表征聚类（`repr_test`）**：冻结各端编码器提取 2,000 张完整 10 类测试集特征，跑 `KMeans(K=10, n_init=20)` 报告 `平均 ACC (最差端 ACC) / ARI`（对齐 *Orchestra / DEC / SCAN*，所有方法同尺公平对比）。
2. **交付聚类（`delivered_proto`）**：零测试集接触，直接用各端实时交付原型 `fits[i]` 按最近中心预测测试集，报告 `NMI / ARI`（对齐 *k-FED / DPC / FINCH*，天然兼容任意估计簇数 $\hat{K}$）。

## 关键实验结果

### 表 1：浅层异构单层 MLP（`128 / 256`，300 轮，种子 `1501, 1502` 均值）

| 场景 | 方法（簇数 $K$） | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | ---: | ---: | ---: |
| **IID 随机池** | `Local_AE`（纯私有） | 57.25% (54.30%) / `0.419` | — | 0.00 |
| | `Local_AE_pub`（+公共重建） | 56.47% (52.18%) / `0.418` | — | 0.00 |
| | `Hetero-SSFL` | 45.03% (42.83%) / `0.266` | — | 148.01 |
| | `adaptive_k_orig`（旧版 `[12, 4]`） | 45.13% (44.38%) / `0.328` | `0.462 / 0.303` | 67.98 |
| | 固定 $K$ 参照：`v2_nearest` (`K=10`) | 56.47% (**55.13%**) / `0.418` | `0.515 / 0.362` | 81.01 |
| | **主方法：`adaptive_k_primary` (`[14, 13]`)** | **57.31%** (53.83%) / **`0.426`** | **`0.557 / 0.385`** | **73.67** |
| **Dirichlet 0.1 随机池** | `Local_AE`（纯私有） | 53.18% (47.35%) / `0.376` | — | 0.00 |
| | `Local_AE_pub`（+公共重建） | 56.80% (53.80%) / `0.422` | — | 0.00 |
| | `Hetero-SSFL` | 47.10% (44.43%) / `0.298` | — | 148.01 |
| | `adaptive_k_orig`（旧版 `[12, 4]`） | 40.50% (39.03%) / `0.285` | `0.419 / 0.258` | 66.83 |
| | 固定 $K$ 参照：`v2_nearest` (`K=10`) | **58.31% (55.30%) / `0.435`** | `0.486 / 0.337` | 79.93 |
| | **主方法：`adaptive_k_primary` (`[14, 10]`)** | 56.96% (53.85%) / `0.420` | **`0.498 / 0.336`** | **72.88** |
| **Dirichlet 0.1 长尾池** | `Local_AE`（纯私有） | 53.18% (47.35%) / `0.376` | — | 0.00 |
| | `Local_AE_pub`（+公共重建） | **56.72%** (52.00%) / **`0.419`** | — | 0.00 |
| | `Hetero-SSFL` | 41.74% (36.65%) / `0.233` | — | 148.01 |
| | `adaptive_k_orig`（旧版 `[9, 10]`） | 41.59% (41.23%) / `0.261` | `0.420 / 0.251` | 62.98 |
| | 固定 $K$ 参照：`v2_nearest` (`K=10`) | 54.76% (**52.03%**) / `0.407` | `0.441 / 0.277` | 79.23 |
| | **主方法：`adaptive_k_primary` (`[9, 11]`)** | 54.17% (50.28%) / `0.400` | **`0.444 / 0.271`** | **71.59** |

[浅层 MLP 300 轮完整归档（含全部辅助指标与曲线）](outputs/mnist_v2_decoupled_lr1e4/results_300/README.md)

### 表 2：MNIST 双档异构卷积 `Conv2` + 本地 SSL（小端 `16-32, d=32` / 大端 `24-48, d=64`，150 轮 CUDA，**4 种子 `1501–1504` 均值 ± 标准差**）

| 场景 | 方法（同本地 `L4_simclr_vicreg`） | 估计 $K$ | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | :---: | ---: | ---: | ---: |
| **IID 随机池** | `Local`（纯本地） | — | 87.58±1.91% (82.22%) / `0.763±0.027` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 87.01±1.64% (**85.99%**) / `0.743±0.031` | — | 103.86 |
| | **默认统一：`Adaptive-K`（`Top-5+Ward`, `co=0.25`）** | `[13,12,15,8]` | **88.24±1.56%** (84.25%) / **`0.769±0.027`** | **`0.747±0.031 / 0.642±0.067`** | **31.55** |
| **Dirichlet 0.1 随机池** | `Local`（纯本地） | — | 86.46±0.94% (**81.85%**) / `0.745±0.005` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 85.36±0.56% (81.04%) / `0.722±0.020` | — | 103.86 |
| | **默认统一：`Adaptive-K`（`Top-5+Ward`, `co=0.25`）** | `[16,10,12,8]` | **86.47±0.90%** (78.96%) / **`0.746±0.015`** | **`0.684±0.035 / 0.560±0.066`** | **31.57** |
| **Dirichlet 0.1 长尾池** | `Local`（纯本地） | — | 82.35±3.20% (74.06%) / `0.700±0.040` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 83.12±4.37% (75.65%) / `0.708±0.051` | — | 103.86 |
| | **默认统一：`Adaptive-K`（`Top-5+Ward`, `co=0.25`）** | `[10,12,14,9]` | **85.25±1.93% (79.28%) / `0.727±0.030`** | **`0.613±0.036 / 0.455±0.052`** | **31.52** |

[Conv2 + SSL 150 轮完整归档（含 4 种子明细、L2/L3 与 co=1.0 先导对照及全部辅助指标）](outputs/mnist_conv_ssl_pilot/results_150/README.md)

### 表 3：CIFAR-10 跨架构预训练主干三方对照（小端 `MobileNetV2` / 大端 `ResNet-18`，150 轮 CUDA）

6 端样本量异构（`500 / 1000 / 1500` × 2）、无标签公共池 `512` 张；小端冻结 `MobileNetV2`（`1280 → 64` 适配头）、大端冻结 `ResNet-18`（`512 → 128` 适配头），三方使用完全相同的 `L4_simclr_vicreg` 本地目标与统一默认超参（`Top-5 + Ward, co=0.25, W50`）。

| 场景 | 方法（同本地 `L4_simclr_vicreg`） | 估计 $K$ | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | :---: | ---: | ---: | ---: |
| **IID 随机池** | `Local`（纯本地） | — | **62.80%** (56.47%) / **`0.415`** | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 60.28% (**56.55%**) / `0.400` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | **`[11, 11]`** | 60.53% (56.33%) / `0.384` | **`0.504 / 0.360`** | **35.03** |
| **Dirichlet 0.1 随机池** | `Local`（纯本地） | — | 55.55% (49.45%) / **`0.362`** | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 55.10% (51.05%) / `0.355` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | **`[5, 9]`** | **55.84% (51.92%)** / `0.348` | **`0.421 / 0.278`** | **35.09** |
| **Dirichlet 0.1 长尾池** | `Local`（纯本地） | — | 52.50% (43.90%) / `0.320` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | **54.54% (51.30%) / `0.335`** | — | 183.02 |
| | **`Adaptive-K`（主方法）** | `[5, 2]` | 53.03% (49.10%) / `0.314` | **`0.316 / 0.164`** | **34.88** |

[CIFAR-10 跨架构预训练主干 150 轮完整归档（含全部辅助指标）](outputs/cifar10_hetero_pretrained/results_150/README.md)

### 表 4：STL-10 跨架构预训练主干三方对照（小端 `MobileNetV2` / 大端 `ResNet-18`，150 轮 CUDA，**4 种子 `1501–1504` 均值 ± 标准差**）

`96×96` RGB，6 端样本量异构（`300 / 600 / 900` × 2）、无标签公共池 `512` 张；小端冻结 `MobileNetV2`（`1280 → 64` 适配头）、大端冻结 `ResNet-18`（`512 → 128` 适配头），与 CIFAR-10 完全一致的 `L4_simclr_vicreg` 本地目标与统一默认超参（`Top-5 + Ward, co=0.25, W50`）。

| 场景 | 方法（同本地 `L4_simclr_vicreg`） | 估计 $K$ | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | :---: | ---: | ---: | ---: |
| **IID 随机池** | `Local`（纯本地） | — | 91.20±0.23% (90.19%) / `0.816±0.005` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 91.11±0.05% (90.16%) / `0.814±0.002` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | `[11,10,9,9]` | **91.48±0.14% (90.94%) / `0.822±0.002`** | **`0.828±0.009 / 0.771±0.029`** | **28.82** |
| **Dirichlet 0.1 随机池** | `Local`（纯本地） | — | 90.84±0.32% (89.96%) / `0.809±0.006` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 91.13±0.22% (90.39%) / `0.815±0.004` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | `[11,16,9,13]` | **91.14±0.15% (90.40%) / `0.815±0.004`** | **`0.783±0.018 / 0.701±0.035`** | **30.06** |
| **Dirichlet 0.1 长尾池** | `Local`（纯本地） | — | 88.89±0.64% (86.03%) / `0.776±0.010` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 89.67±1.42% (**88.31%**) / `0.788±0.026` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | `[16,7,15,9]` | **89.95±0.52%** (88.24%) / **`0.795±0.008`** | **`0.706±0.026 / 0.571±0.045`** | **31.36** |

[STL-10 跨架构预训练主干 150 轮完整归档（含全部辅助指标）](outputs/stl10_hetero_pretrained/results_150/README.md)

## 复现

离线单元测试与合成冒烟（无需下载 MNIST，覆盖自适应 $K$ 主方法与固定 $K$ 参照方法）：

```powershell
python -B -m pytest experiments/public_consensus_kmeans/ -q --import-mode=importlib
```

运行双档异构卷积 `Conv2` + `L4_simclr_vicreg` + `Adaptive-K`（推荐配置，支持 `--mode adaptive_k` / `--mode local` 与 `--device cuda`）：

```powershell
python -B -m experiments.public_consensus_kmeans.adaptive_k_conv_ssl `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_DIR> `
  --mode adaptive_k --device cuda --rounds 150 `
  --seeds 1501 1502 --scenarios iid dirichlet_0.1 long_tail
```

运行同本地强对照 `Hetero-L4-CKA`（`L4_simclr_vicreg` + Hetero-SSFL Linear-CKA）：

```powershell
python -B -m experiments.public_consensus_kmeans.hetero_l4_cka_control `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_DIR> `
  --device cuda --rounds 150 --seeds 1501 1502 --scenarios iid dirichlet_0.1 long_tail
```

运行浅层 MLP 自适应 $K$ 主方法（3 场景 × 2 种子 × 300 轮）：

```powershell
python -B -m experiments.public_consensus_kmeans.unknown_k_baseline `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_DIR> `
  --rounds 300 --seeds 1501 1502 --scenarios iid dirichlet_0.1 long_tail
```

运行固定 $K=10$ 参照方法（`consensus_anchor_adaptive_v2_nearest`，支持 `-Resume` 断点续跑）：

```powershell
./Start-AdaptiveConsensus300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> -Output <EMPTY_DIR>
```

## 历史归档（旧评估口径）

以下研究阶段使用旧 `legacy_private` 口径，暂不与上表混排，保留用于追溯：
- [旧未知簇数基线 A 原始归档](outputs/unknown_k_baseline_a/summary_300.csv) · [旧等容 vs 最近中心容量对照](outputs/mnist_v2_public_capacity/results_300/README.md) · [旧等容 v2 四种子与外部基线归档](outputs/mnist_adaptive_consensus_v2/results_full/README.md) · [历史研究索引](docs/RESEARCH_HISTORY.md) · [历史对照的预算口径](docs/BASELINE_ANALYSIS.md)

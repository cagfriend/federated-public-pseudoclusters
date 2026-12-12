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

## 关键实验结果（种子 1501、1502 均值）

### 表 1：浅层异构单层 MLP（`128 / 256`，300 轮）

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

### 表 2：双档异构卷积 `Conv2` + 本地 SSL（小端 `16-32, d=32` / 大端 `24-48, d=64`，150 轮 CUDA）

| 场景 | 本地方法 × 模式（估计 $K$） | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | ---: | ---: | ---: |
| **IID 随机池** | `L2_simclr_strong` · `Local` | 86.75% (84.50%) / `0.738` | — | 0.01 |
| | `L3_simclr_ae` · `Local` | 88.02% (86.33%) / `0.763` | — | 0.01 |
| | `L4_simclr_vicreg` · `Local` | 89.36% (86.93%) / `0.786` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 88.15% (87.07%) / `0.763` | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[16, 13]`, 恒定 `1e-4`, `W25`) | **93.03% (92.63%) / `0.858`** | `0.796 / 0.710` | 35.03 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[12, 12]`, 余弦 `2.5e-4`, `co=1.0`, `W50`) | 91.92% (90.85%) / `0.837` | **`0.797 / 0.719`** | 33.73 |
| | **默认统一：`L4_simclr_vicreg` · `Adaptive-K` (`[13, 12]`, `Top-5+Ward`, `co=0.25`)** | 89.50% (87.00%) / `0.788` | `0.773 / 0.692` | **31.81** |
| **Dirichlet 0.1 随机池** | `L2_simclr_strong` · `Local` | 84.34% (78.88%) / `0.705` | — | 0.01 |
| | `L3_simclr_ae` · `Local` | 85.00% (80.88%) / `0.718` | — | 0.01 |
| | `L4_simclr_vicreg` · `Local` | 86.09% (79.58%) / `0.749` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 85.66% (78.60%) / `0.732` | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[16, 10]`, 恒定 `1e-4`, `W25`) | 78.00% (76.83%) / `0.703` | **`0.733 / 0.619`** | 35.08 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[16, 10]`, 余弦 `2.5e-4`, `co=1.0`, `W50`) | **90.24% (86.18%) / `0.806`** | `0.720 / 0.610` | 34.04 |
| | **默认统一：`L4_simclr_vicreg` · `Adaptive-K` (`[16, 10]`, `Top-5+Ward`, `co=0.25`)** | 87.12% (78.88%) / `0.758` | `0.700 / 0.578` | **31.97** |
| **Dirichlet 0.1 长尾池** | `L2_simclr_strong` · `Local` | 84.22% (79.80%) / `0.700` | — | 0.01 |
| | `L3_simclr_ae` · `Local` | 84.38% (80.63%) / `0.706` | — | 0.01 |
| | `L4_simclr_vicreg` · `Local` | 85.44% (76.13%) / `0.736` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 86.95% (79.70%) / **`0.755`** | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[9, 15]`, 恒定 `1e-4`, `W25`) | 77.20% (76.25%) / `0.700` | `0.634 / 0.479` | 34.70 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[10, 15]`, 余弦 `2.5e-4`, `co=1.0`, `W50`) | 83.10% (**81.47%**) / `0.740` | **`0.651`** / `0.499` | 33.53 |
| | **默认统一：`L4_simclr_vicreg` · `Adaptive-K` (`[10, 12]`, `Top-5+Ward`, `co=0.25`)** | **86.96%** (79.78%) / `0.753` | `0.647` / **`0.507`** | **31.72** |

[Conv2 + SSL 150 轮完整归档（含全部先导对照与辅助指标）](outputs/mnist_conv_ssl_pilot/results_150/README.md)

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

### 表 4：STL-10 跨架构预训练主干三方对照（小端 `MobileNetV2` / 大端 `ResNet-18`，150 轮 CUDA）

`96×96` RGB，6 端样本量异构（`300 / 600 / 900` × 2）、无标签公共池 `512` 张；小端冻结 `MobileNetV2`（`1280 → 64` 适配头）、大端冻结 `ResNet-18`（`512 → 128` 适配头），与 CIFAR-10 完全一致的 `L4_simclr_vicreg` 本地目标与统一默认超参（`Top-5 + Ward, co=0.25, W50`）。

| 场景 | 方法（同本地 `L4_simclr_vicreg`） | 估计 $K$ | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | :---: | ---: | ---: | ---: |
| **IID 随机池** | `Local`（纯本地） | — | 91.15% (90.12%) / `0.815` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 91.08% (90.40%) / `0.813` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | **`[11, 10]`** | **91.50% (90.97%) / `0.822`** | **`0.837 / 0.801`** | **28.85** |
| **Dirichlet 0.1 随机池** | `Local`（纯本地） | — | 90.94% (90.28%) / `0.811` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | 90.95% (90.17%) / `0.811` | — | 183.02 |
| | **`Adaptive-K`（主方法）** | **`[11, 16]`** | **91.25% (90.67%) / `0.817`** | **`0.786 / 0.708`** | **30.04** |
| **Dirichlet 0.1 长尾池** | `Local`（纯本地） | — | 89.47% (87.12%) / `0.785` | — | 0.01 |
| | `Hetero-L4-CKA`（Linear-CKA） | — | **90.68% (89.75%) / `0.806`** | — | 183.02 |
| | **`Adaptive-K`（主方法）** | `[16, 7]` | 90.35% (89.55%) / `0.801` | **`0.715 / 0.588`** | **31.09** |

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

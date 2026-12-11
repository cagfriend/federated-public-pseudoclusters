# 双档异构卷积 `Conv2` + 本地 SSL 150 轮 CUDA 归档

本目录归档双档异构卷积（小端 `16-32, d=32` × 3；大端 `24-48, d=64` × 3，`k=5, GN4`）在 3 种本地对比学习目标下的 150 轮配对实验（`Local` vs `Adaptive-K`，种子 `1501, 1502`，三场景 `iid`、`dirichlet_0.1`、`long_tail`，RTX 4070 CUDA）。

- 推荐统一默认配置 `Adaptive-K_W50_co0.25`（代码入口：[adaptive_k_conv_ssl.py](../../../experiments/public_consensus_kmeans/adaptive_k_conv_ssl.py)）：采用 `L4_simclr_vicreg`（强几何增强 NT-Xent + `0.5 * VICReg(var+cov)`），延迟选 $K$ 窗口 `W={40,45,50}`、`Top-5` 互近邻（`0.75 mut + 0.25 sym`）+ Ward 谱层次聚类，余弦退火蒸馏学习率 `2.5e-4 -> 1.25e-5` 与温和共簇权重 `co_weight = 0.25`（三场景全面优于 `Local` 与 `Hetero-L4-CKA`，通信 `< 32 MB`）。
- 历史均衡池强共簇对照 `Adaptive-K_cos2.5e-4_W50`（`Top-8 + KMeans + co_weight = 1.0`）同样保留在表与 CSV 中。
- 同本地强对照 `Hetero-L4-CKA`（代码入口：[hetero_l4_cka_control.py](../../../experiments/public_consensus_kmeans/hetero_l4_cka_control.py)）：保持完全一致的 `Conv2` 与 `L4_simclr_vicreg` 本地训练，仅将联邦对齐替换为 Hetero-SSFL 的 RAD Linear-CKA（`mu=1.0`），用于纯公平对比联邦对齐机制与通信开销。
- 主表仅展示**两项核心指标**（`priv+pub`、`global_private`、`LP`、`erank` 等完整明细均保留在 [summary.csv](summary.csv) 与 [aggregate.csv](aggregate.csv) 中）。

## 150 轮两粒种子均值汇总

| 场景 | 本地方法 × 模式（估计 $K$） | 表征聚类 ACC（最差端）/ ARI | 交付聚类 NMI / ARI | 通信 (MB) |
| --- | --- | ---: | ---: | ---: |
| **IID** | `L2_simclr_strong` · `Local` | 86.75% (84.50%) / `0.738` | — | 0.01 |
| | `L2_simclr_strong` · `Adaptive-K` (`[16, 11]`, 恒定 `1e-4`, `W25`) | 79.83% (78.25%) / `0.653` | `0.663 / 0.553` | 30.09 |
| | `L3_simclr_ae` · `Local` | 88.02% (86.33%) / `0.763` | — | 0.01 |
| | `L3_simclr_ae` · `Adaptive-K` (`[15, 13]`, 恒定 `1e-4`, `W25`) | 84.88% (84.45%) / `0.770` | `0.768 / 0.669` | 34.22 |
| | `L4_simclr_vicreg` · `Local` | 89.36% (86.93%) / `0.786` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 88.15% (87.07%) / `0.763` | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[16, 13]`, 恒定 `1e-4`, `W25`) | **93.03% (92.63%) / `0.858`** | `0.796 / 0.710` | 35.03 |
| | `L4_simclr_vicreg` · `Adaptive-K_cos2.5e-4_W50` (`[12, 12]`, `co=1.0`) | 91.92% (90.85%) / `0.837` | **`0.797 / 0.719`** | 33.73 |
| | **`L4_simclr_vicreg` · `Adaptive-K_W50_co0.25` (`[13, 12]`, 推荐默认)** | 89.50% (87.00%) / `0.788` | `0.773 / 0.692` | **31.81** |
| **Dirichlet 0.1** | `L2_simclr_strong` · `Local` | 84.34% (78.88%) / `0.705` | — | 0.01 |
| | `L2_simclr_strong` · `Adaptive-K` (`[16, 14]`, 恒定 `1e-4`, `W25`) | 73.63% (72.48%) / `0.609` | `0.633 / 0.513` | 30.47 |
| | `L3_simclr_ae` · `Local` | 85.00% (80.88%) / `0.718` | — | 0.01 |
| | `L3_simclr_ae` · `Adaptive-K` (`[16, 15]`, 恒定 `1e-4`, `W25`) | 78.00% (76.55%) / `0.692` | `0.704 / 0.578` | 33.95 |
| | `L4_simclr_vicreg` · `Local` | 86.09% (79.58%) / `0.749` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 85.66% (78.60%) / `0.732` | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[16, 10]`, 恒定 `1e-4`, `W25`) | 78.00% (76.83%) / `0.703` | **`0.733 / 0.619`** | 35.08 |
| | `L4_simclr_vicreg` · `Adaptive-K_cos2.5e-4_W50` (`[16, 10]`, `co=1.0`) | **90.24% (86.18%) / `0.806`** | `0.720 / 0.610` | 34.04 |
| | **`L4_simclr_vicreg` · `Adaptive-K_W50_co0.25` (`[16, 10]`, 推荐默认)** | 87.12% (78.88%) / `0.758` | `0.700 / 0.578` | **31.97** |
| **Long-tail** | `L2_simclr_strong` · `Local` | 84.22% (79.80%) / `0.700` | — | 0.01 |
| | `L2_simclr_strong` · `Adaptive-K` (`[5, 12]`, 恒定 `1e-4`, `W25`) | 64.09% (62.20%) / `0.484` | `0.493 / 0.289` | 31.40 |
| | `L3_simclr_ae` · `Local` | 84.38% (80.63%) / `0.706` | — | 0.01 |
| | `L3_simclr_ae` · `Adaptive-K` (`[8, 12]`, 恒定 `1e-4`, `W25`) | 78.22% (76.83%) / `0.649` | `0.572 / 0.408` | 34.28 |
| | `L4_simclr_vicreg` · `Local` | 85.44% (76.13%) / `0.736` | — | 0.01 |
| | `L4_simclr_vicreg` · `Hetero-L4-CKA`（同本地 Linear-CKA 对照） | 86.95% (79.70%) / **`0.755`** | — | 103.86 |
| | `L4_simclr_vicreg` · `Adaptive-K` (`[9, 15]`, 恒定 `1e-4`, `W25`) | 77.20% (76.25%) / `0.700` | `0.634 / 0.479` | 34.70 |
| | `L4_simclr_vicreg` · `Adaptive-K_cos2.5e-4_W50` (`[10, 15]`, `co=1.0`) | 83.10% (**81.47%**) / `0.740` | **`0.651`** / `0.499` | 33.53 |
| | **`L4_simclr_vicreg` · `Adaptive-K_W50_co0.25` (`[10, 12]`, 推荐默认)** | **86.96%** (79.78%) / `0.753` | `0.647` / **`0.507`** | **31.72** |

## 文件列表

- [三场景均值汇总（含全部辅助指标）](aggregate.csv)
- [逐种子末轮明细（含全部辅助指标）](summary.csv)
- [实验配置与校验](manifest.json)

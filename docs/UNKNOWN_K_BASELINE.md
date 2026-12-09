# 自适应簇数公共共识锚定协议（Adaptive-K 主方法）

## 1. 方法简述

本协议是本仓库当前的**主方法**，入口为 [unknown_k_baseline.py](../experiments/public_consensus_kmeans/unknown_k_baseline.py)。它在**无需先验簇数 $K$**、无标签、编码器宽度（128 / 256）与私有样本数（250 / 500 / 750）双重异构的条件下，利用六个客户端共享的 512 张公共图自动估计统一簇数 $\hat{K} \in \{2,\dots,16\}$ 并完成跨端关系蒸馏。

相比早期基线 A（`{1,3,5}` 轮取最大绝对谱间隙 + `pub_lr=1e-3`），当前主方法做了四项核心升级（均零新增上行通信）：
1. **零通信公共池本地重建锚定（`--public-ae-anchor`，默认开启）**：每轮私有 AE 重建后顺带重建本地已有的 512 张公共图，为缺类小端提供全类别几何保真锚点。
2. **$K$-free 纯几何热身与稳健选 $K$ 窗口（`--select-rounds 15 20 25`）**：前 24 轮先做不依赖 $K$ 的纯几何通道 KL 蒸馏（`lr=1e-4`），待表征稳定后再在第 15、20、25 轮上报 Top‑8 近邻图估计 $K$。
3. **“宁多勿少”谱间隙峰值规则（`--peak-alpha 0.7`）**：取三轮谱间隙中位数满足 $\tilde{g}(k) \ge 0.7 \max_j \tilde{g}(j)$ 的最大 $k$，彻底消除早期粗二分（如 $K=4$ 巨簇塌缩）的严重低估。
4. **稳健公开蒸馏步长（`--public-distill-lr 1e-4`）**：防止长期关系 KL 蒸馏压塌 128/256 维编码器的有效秩。

已知 $K=10$ 的参照方法 [Adaptive Consensus v2（最近中心分配）](ADAPTIVE_KNN_CONSENSUS.md) 继续完整保留在 [consensus_study.py](../experiments/public_consensus_kmeans/consensus_study.py)。

## 2. 具体实现

代码复用仓库的数据划分、留一加权互近邻共识图（`loo_mutual_knn_consensus_graph`）、报文编解码和 10 轮轮换通信账本。

1. **本地重建与 $K$-free 热身（第 1–24 轮）**：每轮各端对私有样本和本地 512 张公共图各做 1 epoch MSE 重建；在第 25 轮定 $K$ 之前，仅上报量化公共余弦，以留一平均几何分布为教师做 `Adam(lr=1e-4)` 关系 KL 蒸馏。
2. **估计公共簇数与划分（第 15、20、25 轮）**：在 $t \in \{15, 20, 25\}$ 轮上报 Top‑8 公共近邻图，构造留一加权互近邻共识图，计算归一化拉普拉斯前 17 个特征值。对每个 $k \in \{2,\dots,16\}$ 计算三轮谱间隙 $g_t(k)=\lambda_{t,k+1}-\lambda_{t,k}$ 的中位数 $\tilde{g}(k)$，选取满足 $\tilde{g}(k) \ge 0.7 \max_j \tilde{g}(j)$ 的最大 $k$。用第 25 轮前 $k$ 个特征向量做行归一化并跑 KMeans 划分公共样本，协调端一次性广播 $k$ 和 512 个簇编号。
3. **拟合本地原型（第 25 轮起每 5 轮）**：以各公共簇在本端编码空间的均值初始化，保留全部 $k$ 个原型，执行 5 步锚定 EM 更新：
   ```math
   \mu_{c,j} =
   \frac{\sum_{x\in S^{\mathrm{priv}}_{c,j}} z_c(x)
   +0.25\sum_{u\in S^{\mathrm{pub}}_j} z_c(u)}
   {n_j^{\mathrm{priv}}+0.25n_j^{\mathrm{pub}}}.
   ```
   用私有与公共样本的最近、次近平方距离差的中位数除以 $\log 4$ 设定软归属温度（下限 $10^{-8}$），公共样本软归属按行量化为 uint8。
4. **去背景共簇调制关系蒸馏（第 25–300 轮）**：每轮各端上报量化余弦与 $512 \times k$ 软归属。用端内均值背景率 $b_c=\|\bar q_c\|_2^2$ 将共簇分数修正为 $\mathrm{clip}((q_{c,u}^\top q_{c,v}-b_c)/(1-b_c), 0, 1)$，无区分度归属不参与投票。对每个学生留一平均其他端几何证据与可用共簇分数，构造教师 `geom × (1 + 平均共簇分数)` 并逐行归一化量化下发；学生以 4 步 `Adam(lr=1e-4)` 做 KL 蒸馏。

## 3. 300 轮解耦评估结果（种子 1501、1502 均值）

统一在解耦评估口径下与旧版 `adaptive_k_orig`、已知 $K=10$ 参照方法 `v2_nearest` 及零通信 `Local_AE_pub` 对比（完整明细见 [新口径 300 轮归档](../outputs/mnist_v2_decoupled_lr1e4/results_300/README.md)）：

| 场景 | 方法（估计 $K$） | `repr_test` ACC (NMI / ARI) | `priv+pub` ACC | `delivered_proto` NMI / ARI | 通信 (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| **IID** | `adaptive_k_orig` (`[12, 4]`) | 45.13% (`0.467 / 0.328`) | 45.15% | `0.462 / 0.303` | 67.98 |
| | **`adaptive_k_primary` (`[14, 13]`)** | **57.31% (`0.568 / 0.426`)** | 54.03% | **`0.557 / 0.385`** | **73.67** |
| | *已知 $K=10$ 参照：`v2_nearest`* | *56.47% (`0.557 / 0.418`)* | *55.06%* | *`0.515 / 0.362`* | *81.01* |
| **Dirichlet 0.1** | `adaptive_k_orig` (`[12, 4]`) | 40.50% (`0.433 / 0.285`) | 41.29% | `0.419 / 0.258` | 66.83 |
| | **`adaptive_k_primary` (`[14, 10]`)** | **56.96% (`0.559 / 0.420`)** | 47.35% | **`0.498 / 0.336`** | **72.88** |
| | *已知 $K=10$ 参照：`v2_nearest`* | *58.31% (`0.570 / 0.435`)* | *49.85%* | *`0.486 / 0.337`* | *79.93* |
| **Long-tail** | `adaptive_k_orig` (`[9, 10]`) | 41.59% (`0.425 / 0.261`) | 39.38% | `0.420 / 0.251` | 62.98 |
| | **`adaptive_k_primary` (`[9, 11]`)** | **54.17% (`0.546 / 0.400`)** | 41.54% | **`0.444 / 0.271`** | **71.59** |
| | *已知 $K=10$ 参照：`v2_nearest`* | *54.76% (`0.554 / 0.407`)* | *42.82%* | *`0.441 / 0.277`* | *79.23* |

## 4. 运行与复现

```powershell
# 离线单测（无需下载 MNIST）
python -B -m pytest experiments/public_consensus_kmeans/test_unknown_k_baseline.py -q --import-mode=importlib

# 默认运行主方法（3 场景、2 种子、300 轮）
python -B -m experiments.public_consensus_kmeans.unknown_k_baseline `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_OUTPUT_DIR> `
  --rounds 300 --seeds 1501 1502 --scenarios iid dirichlet_0.1 long_tail

# 复现旧版基线 A（{1,3,5} + argmax + lr=1e-3 + 关闭公共重建）
python -B -m experiments.public_consensus_kmeans.unknown_k_baseline `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_OUTPUT_DIR> `
  --select-rounds 1 3 5 --peak-alpha 1.0 --public-distill-lr 1e-3 --no-public-ae-anchor
```

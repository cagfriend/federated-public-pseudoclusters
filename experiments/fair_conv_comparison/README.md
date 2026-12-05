# 公平本地对照实验（卷积编解码骨干：`Conv2_k5_Bilinear` + `ours_public_lr=1e-3`）

> **分支说明**：本实验位于独立分支 `exp/conv-fair-comparison`（基于 `exp/fair-mlp-local` 分叉），用于引入并验证优于纯 2 层 MLP 的异构卷积编解码骨干与配套公共段学习率；**`main` 分支原有主要方法 [consensus_study.py](../public_consensus_kmeans/consensus_study.py) 与 `exp/fair-mlp-local` 的纯 MLP 实验包均保持原样不动**。

---

## 一、实证最优卷积架构与训练配置

### 1. 默认最优卷积骨干：`conv2_gn4_2448`（[models.py](models.py)）
在 23 组单端消融与 6 端异构联邦探针后，锁定兼顾精度、参数量与 CPU 速度的最优 2 层卷积自编码器设计：

* **编码器（`ConvEncoder`）**：
  1. `Conv2d(1 -> c1, kernel_size=5, stride=2, padding=2)` -> `GroupNorm(min(4, c1), c1)` -> `ReLU`（`28×28 -> 14×14`）
  2. `Conv2d(c1 -> c2, kernel_size=5, stride=2, padding=2)` -> `GroupNorm(min(4, c2), c2)` -> `ReLU`（`14×14 -> 7×7`）
  3. **`Flatten()`（保留 `7×7` 空间网格，禁止 GAP `1×1`）-> `Linear(c2 × 49, out_dim)`** 作为 `encode_raw(x)`，再做 `L2` 归一化输出 `encode(x)`。
* **解码器（`BilinearConvDecoder`）**：
  * `Linear(out_dim, c2 × 49)` -> `ReLU` -> `Unflatten(1, (c2, 7, 7))`
  * `Upsample(scale_factor=2, mode='bilinear', align_corners=False)` -> `Conv2d(c2 -> c1, 5, padding=2)` -> `GroupNorm(min(4, c1), c1)` -> `ReLU`
  * `Upsample(scale_factor=2, mode='bilinear', align_corners=False)` -> `Conv2d(c1 -> 1, 5, padding=2)`（外接 `sigmoid` 重建输入）。
* **异构端规格**：
  * **小端（`width=128`，客户端 0–2，样本 `250/500/750`）**：`c1=16, c2=32, out_dim=32`（编解码共 `128,545` 参数，约为 `MLP2` 小端 `419,120` 的 $30.7\%$）。
  * **大端（`width=256`，客户端 3–5，样本 `250/500/750`）**：`c1=24, c2=48, out_dim=64`（可选更大档 `conv2_gn4_3264`：`c1=32, c2=64, out_dim=64`、`508,993` 参数；高偏移/残差备选 `stem_res_2448`；强空间 LN 备选 `conv2_gn1_2448`）。

### 2. 配套最佳超参（[run.py](run.py)）
* **本地 Phase 1（全方法完全一致）**：`ae_epochs=5`, `ae_lr=1e-3`, `mask_prob=0.2`, `w_pos=0.4`, **`w_rep=0.1`**。
* **联邦 Phase 2（关键升级）**：**将卷积骨干下的 `ours_public_lr` 从纯 MLP 的 `3e-4` 提至 `1e-3`**（与 `ext_public_lr=1e-3` 对齐），在 [methods.py](methods.py) 中同步把 `FedMKD` 服务端 `fedmkd_global` 替换为同源大型 `FairConvModel`。

---

## 二、已实测验证的消融与联邦探针记录

完整数字 CSV 归档见 [outputs/fair_conv_comparison/README.md](../../outputs/fair_conv_comparison/README.md)。

### 1. 6 端异构联邦 Phase-2 学习率探针（`seed=1501`、50 轮、`w_rep=0.1`）

| 划分 | 骨干 | 方法 | `ours_public_lr` | r50 ACC | 相对同骨干 `Self` | 最差端 ACC | NMI / ARI |
|---|---|---|---:|---:|---:|---:|---:|
| `iid` | `MLP2` | `Self` | — | `55.44%` | `0.00 pp` | `48.70%` | `0.570 / 0.429` |
| `iid` | `MLP2` | `adaptive_v2` | `3e-4` | `60.26%` | `+4.82 pp` | `55.65%` | `0.592 / 0.461` |
| `iid` | `conv2_gn4_2448` | `Self` | — | `58.52%` | `0.00 pp` | `54.35%` | `0.597 / 0.462` |
| `iid` | `conv2_gn4_2448` | `adaptive_v2` | `1e-4` | `61.32%` | `+2.80 pp` | `56.05%` | `0.615 / 0.491` |
| `iid` | `conv2_gn4_2448` | `adaptive_v2` | `3e-4` | `64.13%` | `+5.61 pp` | `60.70%` | `0.632 / 0.518` |
| **`iid`** | **`conv2_gn4_2448`** | **`adaptive_v2`** | **`1e-3`** | **`65.34%`** | **`+6.82 pp`** | **`63.40%`** | **`0.642 / 0.537`** |
| `dirichlet_0.1` | `MLP2` | `Self` | — | `30.60%` | `0.00 pp` | `15.35%` | `0.326 / 0.167` |
| `dirichlet_0.1` | `MLP2` | `adaptive_v2` | `3e-4` | `32.23%` | `+1.63 pp` | `22.15%` | `0.340 / 0.188` |
| `dirichlet_0.1` | `conv2_gn4_2448` | `Self` | — | `32.16%` | `0.00 pp` | `15.85%` | `0.334 / 0.174` |
| `dirichlet_0.1` | `conv2_gn4_2448` | `adaptive_v2` | `1e-4` | `32.87%` | `+0.71 pp` | `17.70%` | `0.341 / 0.187` |
| `dirichlet_0.1` | `conv2_gn4_2448` | `adaptive_v2` | `3e-4` | `33.23%` | `+1.07 pp` | `20.35%` | `0.352 / 0.200` |
| **`dirichlet_0.1`** | **`conv2_gn4_2448`** | **`adaptive_v2`** | **`1e-3`** | **`37.74%`** | **`+5.58 pp`** | **`24.30%`** | **`0.383 / 0.225`** |

### 2. 单端卷积结构关键消融规律（`seed=1501`、`Self` 50 轮、`N250 / N500`）

* **空间网格不可丢**：保留 `7×7` 展平 `58.9% / 66.5%` 显著胜过 `AdaptiveAvgPool 4×4`（`55.5% / 61.6%`）与 `GAP 1×1`（`41.2% / 43.6%`，抹消数字朝向）。
* **解码器必须用 `bilinear` 卷积**：`58.9% / 66.5%` 优于 `ConvTranspose2d`（`58.1% / 61.5%`）、`nearest`（`59.8% / 62.2%`）与 `mlp` 解码器（`56.5% / 60.7%`，参数量反增至 `273k`）。
* **感受野与容量匹配**：`k=(5,5), 16-32`（`58.9% / 66.5%`）优于过浅过窄玩具卷积 `k=3, 8-16`（`54.9% / 57.0%`）、`k=(4,4)`（`58.4% / 61.6%`）与 3 层 `4×4` 变体（`56.8% / 62.8%`）。
* **备选上限分支**：`stem_res`（加残差块）在 `N500` 达 `68.5%`（随机平移集 `55.0%`），但 `N250` 为 `54.9%` 且耗时约增 `1.6×`；`k5_norm_gn1_ln`（`GN(1,C)`）在 `N250` 达 `61.0%`，`N500` 为 `62.4%`。
* **已知未完待验证边界**：`150/300` 轮多端长程轨迹、卷积骨干上的 `Hetero-SSFL / FedMKD` 直接对比，以及 `ours_public_lr > 1e-3` 尚未完成全量跑测；CPU 上 50 轮 6 端耗时约为 `MLP2` 的 `4.7–5×`。

---

## 三、运行命令

### 1. 单元测试与公平性不变量校验
```powershell
D:\anaconda\python.exe -B -m pytest experiments/fair_conv_comparison/test_fair_conv.py -v
```

### 2. 运行默认最优卷积配置（`conv2_gn4_2448`, `ours_public_lr=1e-3`, `w_rep=0.1`）全量 300 轮对照
```powershell
& .\experiments\fair_conv_comparison\Start-FairConv300.ps1 -Jobs 4
```
中断后断点续跑：
```powershell
& .\experiments\fair_conv_comparison\Start-FairConv300.ps1 -Jobs 4 -Resume
```
或直接跑 50 轮快速对比（如先对比 `Self,consensus_anchor_adaptive_v2,Hetero-SSFL,FedMKD`）：
```powershell
D:\anaconda\python.exe -B -m experiments.fair_conv_comparison.run --arch conv2_gn4_2448 --rounds 50 --jobs 4 --seeds 1501,1502 --partitions iid,dirichlet_0.1 --ours-public-lr 1e-3 --w-rep 0.1 --output outputs/fair_conv_comparison/results_50
```

# 公平本地对照实验（双层纯 MLP + 共用本地更新函数）

> **分支说明**：本实验位于独立分支，用于探索与公平验证无卷积 2 层 MLP 本地编解码器；**`main` 分支原有主要方法入口 [consensus_study.py](../public_consensus_kmeans/consensus_study.py) 与主方法声明保持不变**。

本目录在**不引入卷积层**的前提下，让所有对比方法共享完全相同的 2 层纯 MLP 骨干、`ae_epochs=5` 热身起点以及逐轮 `Phase 1` 本地更新函数（DAE 重建 + 像素局部近邻频谱亲和），公平对比 `Self`、`anchored_stateless`、`consensus_anchor_adaptive_v2`、`Hetero-SSFL` 与 `FedMKD`。

## 一、最佳纯 MLP 配置（已锁定默认：`w_rep = 0.1`）

1. **共享 2 层纯 MLP 编解码器**（[models.py](models.py)）：
   - 小端（客户端 0,1,2，容量 `250/500/750`）：`784 -> 256 (ReLU) -> 32 (L2归一化)`，对称解码器 `32 -> 256 -> 784`
   - 大端（客户端 3,4,5，容量 `250/500/750`）：`784 -> 512 (ReLU) -> 64 (L2归一化)`，对称解码器 `64 -> 512 -> 784`
   - 所有方法均在 `model.encode(x)` 上拟合 `KMeans(K=10)` 评估 `ACC / NMI / ARI`。
2. **完全相同的热身与 Phase 1 本地更新**（[local_trainer.py](local_trainer.py)）：
   - 预热 `ae_epochs = 5` 后克隆完全一致的 `(encoder, decoder)` 到所有 5 个方法；
   - 每轮所有方法均调用同一个 `shared_local_epoch`：`MSE(sigmoid(decoder(encode_raw(x_masked))), x) + w_pos * L_pos(top5像素近邻) + w_rep * L_rep(非对角Gram平方)`；
   - **最佳超参**：`mask_prob=0.2`, `w_pos=0.4`, **`w_rep=0.1`**, `Adam lr=1e-3`, 1 epoch/轮。
3. **Phase 2 纯跨端对比（统一 4 步 `Adam` 公共优化预算）**（[methods.py](methods.py)）：
   - `Self`：跳过 Phase 2（`0 B` 通信）；
   - `anchored_stateless` & `consensus_anchor_adaptive_v2`：保持现有 8-bit 协议与公共图蒸馏（2 层 MLP 上 `ours_public_lr=3e-4`）；
   - `Hetero-SSFL`：去除私有 `SimSiam`，Phase 2 对全量公共集跑 4 步 `Adam(1e-3)` CKA 核对齐；
   - `FedMKD`：去除私有 `BYOL`，Phase 2 用 `Adam(1e-3)` 跑 4 步多教师注意力 NCE + 4 步全局锚定对齐。

---

## 二、试验记录（4 种子 `1501..1504`，300 轮）

详细 CSV/JSON 归档见 [outputs/fair_mlp_comparison/README.md](../../outputs/fair_mlp_comparison/README.md)。

### 1. 主方法 `consensus_anchor_adaptive_v2` 的 `w_rep` 五档消融（核心发现）

| 划分 | `w_rep` | r0 → r50 → r100 → r200 → r300 轨迹 | r300 ACC | 最差端 ACC | NMI / ARI | `coP`（公共边纯度） |
|---|---:|---|---:|---:|---:|---:|
| `dirichlet_0.1` | `0.00` | `30.51 → 36.69 → 36.68 → 36.76 → 36.27%` | 36.27% | 23.62% | 0.349 / 0.225 | 0.393 |
| `dirichlet_0.1` | `0.05` | `29.41 → 34.19 → 35.31 → 36.21 → 36.80%` | 36.80% | 27.67% | 0.360 / 0.223 | 0.398 |
| **`dirichlet_0.1`** | **`0.10`** | **`30.80 → 34.62 → 35.56 → 36.43 → 37.54%`** | **37.54%** | **29.26%** | **0.370 / 0.228** | **0.499** |
| `dirichlet_0.1` | `0.25` | `31.95 → 35.12 → 35.09 → 36.20 → 36.05%` | 36.05% | 26.88% | 0.353 / 0.213 | 0.454 |
| `dirichlet_0.1` | `0.50` | `32.88 → 35.61 → 35.11 → 35.44 → 35.53%` | 35.53% | 25.35% | 0.337 / 0.201 | 0.434 |
| `iid` | `0.00` | `41.89 → 48.06 → 43.06 → 43.41 → 43.22%` | 43.22% | 40.80% | 0.401 / 0.282 | 0.419 |
| `iid` | `0.05` | `39.42 → 54.71 → 55.72 → 57.17 → 57.68%` | 57.68% | 54.47% | 0.567 / 0.437 | 0.480 |
| **`iid`** | **`0.10`** | **`45.87 → 58.13 → 60.11 → 61.46 → 61.79%`** | **61.79%** | **57.61%** | **0.592 / 0.477** | 0.507 |
| `iid` | `0.25` | `50.78 → 60.91 → 61.08 → 61.71 → 60.68%` | 60.68% | 50.31% | 0.582 / 0.464 | 0.580 |
| `iid` | `0.50` | `54.34 → 61.57 → 61.06 → 59.44 → 61.13%` | 61.13% | 52.48% | 0.580 / 0.463 | **0.589** |

结论：`w_rep = 0.0` 因缺乏批内分散正交约束出现表征塌缩（IID 掉至 `43.22%`）；`w_rep = 0.25 / 0.50` 在强 Non-IID 单类批内过度拆散同类并导致中后期过拟合；**`w_rep = 0.10` 在两种划分的平均精度、最差客户端下界与 NMI/ARI 上全部拿到最优，故锁定为默认最佳纯 MLP 配置**。

### 2. 先前 5 方法全量对照基线（`w_rep = 0.50`，4 种子 300 轮）

| 划分 | 方法 | r300 ACC | 相对 `Self` 跨端增量 | 最差端 ACC | 平均通信字节 |
|---|---|---:|---:|---:|---:|
| `iid` | `Hetero-SSFL` | **62.49%** | +0.76 pp | 53.33% | 1,671.22 MB |
| `iid` | `FedMKD` | 62.02% | +0.29 pp | **53.73%** | 4,224.74 MB |
| `iid` | `Self` (零通信) | 61.73% | 0.00 pp | 53.66% | 0 B |
| `iid` | `anchored_stateless` | 61.13% | -0.60 pp | 52.48% | **78.17 MB** |
| `iid` | `consensus_anchor_adaptive_v2` | 61.13% | -0.60 pp | 52.48% | **78.25 MB** |
| `dirichlet_0.1` | `FedMKD` | **35.54%** | +1.38 pp | 22.58% | 4,224.74 MB |
| `dirichlet_0.1` | `consensus_anchor_adaptive_v2` | **35.53%** | +1.37 pp | **25.35%** (+5.83) | **82.85 MB** |
| `dirichlet_0.1` | `Hetero-SSFL` | 34.85% | +0.69 pp | 21.03% | 1,671.22 MB |
| `dirichlet_0.1` | `Self` (零通信) | 34.16% | 0.00 pp | 19.53% | 0 B |
| `dirichlet_0.1` | `anchored_stateless` | 32.48% | -1.69 pp | 20.56% | 87.15 MB |

*(注：目前 `w_rep = 0.1` 下已运行 `consensus_anchor_adaptive_v2` 4 种子 300 轮并取得 `37.54% / 61.79%`，暂未补跑同参数下的其余 4 个对照方法。)*

---

## 三、运行命令

### 1. 单元测试与公平性不变量校验
```powershell
python -B -m pytest experiments/fair_mlp_comparison/test_fair_mlp.py -v
```

### 2. 默认最佳配置（`w_rep = 0.1`）运行全量 300 轮对照
```powershell
& .\experiments\fair_mlp_comparison\Start-FairMlp300.ps1
```
若中断后需要断点续跑：
```powershell
& .\experiments\fair_mlp_comparison\Start-FairMlp300.ps1 -Resume
```
或按需只运行其余 4 个对照（`Self,anchored_stateless,Hetero-SSFL,FedMKD`）：
```powershell
D:\anaconda\python.exe -B -m experiments.fair_mlp_comparison.run --rounds 300 --jobs 8 --seeds 1501,1502,1503,1504 --partitions iid,dirichlet_0.1 --methods Self,anchored_stateless,Hetero-SSFL,FedMKD --output outputs/fair_mlp_comparison/results_300_wrep01_others
```

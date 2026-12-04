# 无状态临时聚合节点下的异构联邦关系蒸馏（MNIST）

本仓库研究**数据/容量异构、同族不同宽度模型（128 / 256）**在共享无标签公共库下，如何在**无中心服务器、临时轮换聚合节点**且每条 300 轮轨迹严格 `< 120 MB` 应用层预算内完成联邦无监督聚类，大幅降低网络总字节与单节点通信峰值。

## 当前主方法

**自适应 KNN 公共共识（`consensus_anchor_adaptive`）** 在单 8-bit 轮换关系蒸馏上复用各端原有的公共 Top-8 邻居图。每五轮由临时聚合者做一次公共谱划分，各客户端根据无标签的公共与私有簇覆盖差异，选择私有 KMeans 或公共锚定中心。默认门控阈值和公共样本权重均为 0.25。

MNIST 的四种子 50 轮配对实验中，自适应版的 IID 平均 ACC 为 **51.88%**，与私有 KMeans 基线相同。强 Non-IID 的平均 ACC 从 **33.56%** 提升到 **36.62%**，最差端从 **27.71%** 提升到 **29.61%**。相较固定 KNN 共识，自适应版的强 Non-IID 均值低 0.18 个百分点，最差端高 0.95 个百分点。新增共识上行是 **0 B**，50 轮实际新增下行约 **14 KB**。默认 300 轮配置的应用层通信上界为 **108.24 MB**。

~~~powershell
python -B -m experiments.public_consensus_kmeans.consensus_study --rounds 50 --seeds 1501,1502,1503,1504 --data-dir ./data --output results/adaptive_knn_50
~~~

[主方法实现与设计动机](docs/ADAPTIVE_KNN_CONSENSUS.md) · [50 轮配对结果与消融](outputs/mnist_adaptive_knn/results_50/README.md) · [实验代码](experiments/public_consensus_kmeans/consensus_study.py)

---

## 原单 8-bit 轮换方法与 300 轮归档

原单 8-bit 协议为 **无状态单 8-bit 轮换关系蒸馏**（入口 [stateless_8bit_study.py](experiments/relation_research/stateless_8bit_study.py)）：客户端每轮**只上传一次** `512×10` 8-bit 软归属矩阵，彻底移除早期冗余的 4-bit `ScoreProtocol` 固定边上传与切主重建链开销，由当轮临时聚合节点直接从同一份 8-bit 软归属同时派生双通道 ESD 教师和 256 边目标，实现 **0 状态迁移、0 重建链** 的纯无状态轮换，并保留两个互补档位：

- **`anchored_stateless`（跨端近邻重排档）**：由对端在每端 Top-3 提案内重排正例；IID 精度高（54.53%），300 轮网络总流量 **77.79–79.81 MB**（累计单端峰值 **26.03–26.72 MB**）。
- **`pairgraph_local_stateless`（本端排序档）**：保留跨端双通道 ESD 教师与固定边目标，仅本地产生排序正负例；300 轮网络总流量降至 **67.87–70.43 MB**（累计单端峰值 **22.75–23.60 MB**），在 IID（54.01%）和强 Non-IID 最差端（29.33%）均保持竞争力。

两者均保留完整的跨端教师交互（本端排序档**不是**纯本地训练）。主 baseline 为同场景异构方法：**同调度轮换 `Hetero-SSFL`、固定 `Hetero-SSFL` 与固定 `FedMKD`**。

[详细实现与公式](docs/METHOD.md) · [主协议 300 轮归档](outputs/mnist_stateless_8bit/results_full/) · [基线机制与比较口径](docs/BASELINE_ANALYSIS.md) · [近期优化与反证](docs/RECENT_OPTIMIZATION.md) · [历史研究与旧 4-bit 版](docs/RESEARCH_HISTORY.md)

---

## 一、共用实验设定与每轮流程

场景：6 个 CPU 客户端，编码器宽度 `[128, 128, 128, 256, 256, 256]`，私有容量 `[250, 500, 750, 250, 500, 750]`；共享 512 张无标签公共 MNIST、测试 2,000 张、10 簇；种子 `1501, 1502`，覆盖 IID 与容量约束 Dirichlet $`\alpha=0.1`$。灰度图展平为 784 维并除以 255，无 AE 预训练。**训练全程不使用标签**，标签仅用于构造对照划分与事后评估。

1. **无状态轮换聚合者**：$`a_t=\left\lfloor \frac{t-1}{10}\right\rfloor \bmod 6`$。300 轮中每端轮流聚合 50 轮、共 29 次切主；因无跨轮协议状态，切主 0 状态迁移、0 重建链，仅计入切主通知与 8 B ACK（29 次共 11,990 B）。
2. **私有本地训练**：在线编码器 $`h=\mathrm{ReLU}(W_cx+b_c),\quad z=h/\max(\lVert h\rVert_2,10^{-12})`$，线性解码器 $`\widehat{x}=\sigma(D_ch+d_c)`$。每轮按 batch = 64 遍历 1 个私有 epoch，以 `Adam(enc+dec, lr=1e-3)` 最小化重建 MSE；原生线性头以 `SGD(0.1)` 拟合固定的初始私有 KMeans 伪标签且输入 `detach()`，不向编码器回传梯度。
3. **单次 8-bit 上传与双目标派生**：每 5 轮在私有特征上刷新 KMeans 中心与温度 $`\tau_c`$，算公共软归属 $`q_{c,u}`$。每轮轮换 256 查询 × 112 候选（28,672 关系），非聚合端**仅上传一次** 8-bit 余弦矩阵（`256×112`）与 8-bit 软归属矩阵（`512×10`）。聚合者解码后由**同一份软归属**同时派生：
   - **稠密双通道 ESD 教师（排除学生自身，$`\tau=0.1`$）**：先指数、再跨其余 5 端平均、再行归一化、最后两通道等权混合，量化为 8-bit（`256×112`）下发：

$$
\begin{aligned}
P_c(v\mid u) &= \tfrac12\operatorname{Norm}_v\left[\sum_{j\ne c}e^{(s^{\cos}_{j,uv}-1)/0.1}\right]\\
&\quad + \tfrac12\operatorname{Norm}_v\left[\sum_{j\ne c}e^{(s^{\mathrm{co}}_{j,uv}-1)/0.1}\right].
\end{aligned}
$$

   - **固定 256 边平均共簇目标（含全部 6 端）**：在确定性固定匹配边 $`E`$ 上直接求 $`\tfrac16\sum_{j=0}^{5}\widehat q_{j,u}^{\top}\widehat q_{j,v}`$，量化为 256 B uint8 向量（`kind=10`，每端每轮 ≤272 B）下发，得到 $`\bar r_{uv}\in[0,1]`$。所有矩阵与向量均逐包选取 DEFLATE 与原始字节中较短者无损传输。
4. **五视图近邻图**：融合原图与 4 个一像素平移视图特征 $`\bar z=\operatorname{Normalize}\left(0.5z+0.125\sum_a z(T_ax)\right)`$，在 512 图上取 Top-8 邻居，第 $`r`$ 邻居给前向加 $`2(9-r)`$、反向加 $`9-r`$ 得到单端票分 $`V_c(u,v)`$。
5. **公开关系蒸馏（4 步 Adam + EMA）**：256 查询分 4 批、128 抽样固定边分 2 批循环复用 2 遍；每步先以 0.99 更新 EMA 键编码器 $`\widetilde{\theta}_c`$，再以独立 `Adam(enc, lr=1e-3)` 最小化：

$$
L^{\mathrm{pub}}=L^{\mathrm{edge}}+L^{\mathrm{KD}}+L^{\mathrm{rank}}
$$

$$
L^{\mathrm{edge}}=\operatorname{mean}_{(u,v)\in B_E}\left\{\bar r_{uv}(1-z_u^\top z_v)+(1-\bar r_{uv})[z_u^\top z_v-0.5]_+^2\right\}
$$

$$
L^{\mathrm{KD}}=\operatorname{mean}_{u\in B_Q}\operatorname{KL}\left(\widehat P_c(\cdot\mid u)\,\middle\|\,\operatorname{softmax}_v(z_u^\top\widetilde z_v/0.1)\right)
$$

$$
L^{\mathrm{rank}}=0.25\,\operatorname{mean}_{u\in B_Q}\left[0.10+z_u^\top\widetilde z_{n_c(u)}-z_u^\top\widetilde z_{p_c(u)}\right]_+
$$

完整温度、量化与通信上界推导见 [详细方法文档](docs/METHOD.md)。

---

## 二、两档差异：跨端近邻重排 vs 本端排序

记本端票分 $`V_c(u,v)`$、当轮 112 候选集 $`C_t(u)`$、本端前三提案 $`\Pi_c(u)`$：

| 项目 | `anchored_stateless`（跨端重排） | `pairgraph_local_stateless`（本端排序） |
| --- | --- | --- |
| 综合票分 | $`S_c=V_c+\tfrac15\sum_{j\ne c}V_j`$ | 仅用 $`V_c`$ |
| 正例 $`p_c(u)`$ | $`\arg\max_{v\in\Pi_c(u)}S_c(u,v)`$ | $`\arg\max_{v\ne u}V_c(u,v)`$ |
| 负例 $`n_c(u)`$ | $`\arg\min_{v\in C_t(u),\,v\ne p_c(u)}S_c(u,v)`$ | $`\arg\min_{v\in C_t(u),\,v\ne p_c(u)}V_c(u,v)`$ |
| 额外报文 | 五非聚合端各上行 `512×8` uint16、下行 `256×2` uint16 | **0 字节** |
| 300 轮严格上界 | `108,077,696 B`（108.08 MB < 120 MB） | `94,205,696 B`（94.21 MB < 120 MB） |

---

## 三、300 轮同场景对照结果（1501 / 1502 均值）

所有方法在同一案例下使用严格一致的输入数据、初始编码器与私有特征 KMeans 评估（1 MB = 1,000,000 B；累计峰值先逐轨迹取节点最大收发量，再对两颗种子取平均）。

### 1. 强 Non-IID（Dirichlet $`\alpha=0.1`$）

| 方法 | 平均 ACC | 平均最差端 ACC | 网络总 MB | 单端累计峰值 MB | 单端单轮峰值 KB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`anchored_stateless`（单 8-bit 主协议）** | 33.40% | 27.95% | **79.81** | **26.72** | **287.5** |
| **`pairgraph_local_stateless`（单 8-bit 主协议）** | 33.38% | **29.33%** | **70.43** | **23.60** | **256.5** |
| 历史 `anchored_rotating`（4-bit+8-bit 旧版） | 34.24% | 29.58% | 80.71 | 27.01 | 297.1 |
| 历史 `pairgraph_local_rotating`（4-bit+8-bit 旧版） | 34.43% | 29.85% | 71.44 | 23.93 | 264.0 |
| `Hetero-SSFL_rotating`（直接基线） | **35.22%** | 28.20% | 178.44 | 59.78 | 1,541.3 |
| `Hetero-SSFL_fixed` | **35.22%** | 28.20% | 148.01 | 148.01 | 820.3 |
| `FedMKD_fixed` | 32.28% | 18.65% | 2,138.78 | 2,138.78 | 7,129.3 |

相对直接基线轮换 `Hetero-SSFL`：`anchored_stateless` 总字节 **−55.27%**、累计峰值 **−55.31%**、单轮峰值 **−81.35%**（平均 ACC −1.81 pp、最差端 −0.25 pp）；`pairgraph_local_stateless` 总字节 **−60.53%**、累计峰值 **−60.53%**、单轮峰值 **−83.36%**（平均 ACC −1.83 pp、**最差端 +1.13 pp**）。

### 2. IID

| 方法 | 平均 ACC | 平均最差端 ACC | 网络总 MB | 单端累计峰值 MB | 单端单轮峰值 KB |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`anchored_stateless`（单 8-bit 主协议）** | **54.53%** | **52.73%** | **77.79** | **26.03** | **276.5** |
| **`pairgraph_local_stateless`（单 8-bit 主协议）** | **54.01%** | **52.60%** | **67.87** | **22.75** | **243.8** |
| 历史 `anchored_rotating`（4-bit+8-bit 旧版） | 54.58% | 53.53% | 78.37 | 26.24 | 289.3 |
| 历史 `pairgraph_local_rotating`（4-bit+8-bit 旧版） | 51.45% | 50.43% | 68.41 | 22.91 | 256.8 |
| `Hetero-SSFL_rotating`（直接基线） | 45.13% | 42.18% | 178.44 | 59.78 | 1,541.3 |
| `Hetero-SSFL_fixed` | 45.13% | 42.18% | 148.01 | 148.01 | 820.3 |
| `FedMKD_fixed` | 48.71% | 43.85% | 2,138.78 | 2,138.78 | 7,129.3 |

相对轮换 `Hetero-SSFL`：`anchored_stateless` 平均 ACC **+9.41 pp**、总字节 **−56.41%**；`pairgraph_local_stateless` 平均 ACC **+8.88 pp**、总字节 **−61.96%**（且相比旧 4-bit 版 `pairgraph_local_rotating` 在 IID 提升 **+2.56 pp**，四案例总均值从 42.94% 升至 **43.70%**）。

### 3. 两种比较口径必须区分（同 300 轮 vs 同字节预算）

上表是**同 300 轮**口径。若改按**同字节预算（约 70–80 MB）**比较，强 Non-IID 结论会反转：

| 划分 | 方法与轮次 | 网络总字节 | 平均 ACC | 平均最差端 |
| --- | --- | ---: | ---: | ---: |
| Non-IID | `Hetero-SSFL_rotating`（120 轮） | 70.94 MB | **37.30%** | 29.45% |
| Non-IID | `Hetero-SSFL_rotating`（130 轮） | 76.91 MB | 37.17% | **30.95%** |
| Non-IID | `anchored_stateless`（300 轮） | 79.81 MB | 33.40% | 27.95% |
| Non-IID | `pairgraph_local_stateless`（300 轮） | 70.43 MB | 33.38% | 29.33% |
| IID | `Hetero-SSFL_rotating`（130 轮） | 76.91 MB | 42.40% | 36.90% |
| IID | `anchored_stateless`（300 轮） | 77.79 MB | **54.53%** | **52.73%** |
| IID | `pairgraph_local_stateless`（300 轮） | 67.87 MB | 54.01% | 52.60% |

因此，“省字节”的结论只在**同 300 轮**口径成立；按同字节预算比较时，强 Non-IID 平均 ACC 优势属于早停的 `Hetero-SSFL`，而本协议的优势体现在 **IID 精度、单轮低峰值（低 5–6 倍）、长程无维度塌缩与无状态切主**。机制诊断（有效秩、预测头塌缩与 CKA 饱和）见 [基线机制分析](docs/BASELINE_ANALYSIS.md)。

### 4. 逐案例明细（ACC / 最差端）

| 案例 | `anchored_stateless` | `pairgraph_local_stateless` |
| --- | ---: | ---: |
| `1501 IID` | 58.72% / 57.15% | **59.54% / 58.45%** |
| `1502 IID` | **50.35% / 48.30%** | 48.48% / 46.75% |
| `1501 Non-IID` | **35.33%** / 29.40% | 35.27% / **30.80%** |
| `1502 Non-IID` | 31.48% / 26.50% | **31.50% / 27.85%** |

![无状态单 8-bit 协议与基线 300 轮对比曲线](outputs/mnist_stateless_8bit/results_full/comparison_curves.png)

---

## 四、为什么改用单 8-bit 无状态协议（与旧 4-bit 版的权衡）

- **消除上行冗余**：旧版每轮既传 4-bit 固定边共簇值，又传精度更高的 8-bit `512×10` 软归属，上行信息 100% 重叠；新版只传一次 8-bit 软归属。
- **真正无状态切主**：彻底删除有状态的 `ScoreProtocol` 差分编码，换主时 **0 状态迁移、0 重建链**，总通信再省 **0.54–1.11 MB（0.8%–1.5%）**，单轮峰值再降 **8–13 KB（3%–5%）**。
- **精度取舍透明说明**：因固定边目标从粗 4-bit（步长 1/15）改为 8-bit（步长 1/255），300 轮数值轨迹存在小幅分叉：`pairgraph_local` 四案例均值从 42.94% 升至 **43.70%（+0.75 pp）**，`anchored` 从 44.41% 微降至 **43.97%（−0.44 pp）**；Non-IID 两版均值略低约 0.8–1.0 pp（2 种子下处于常见随机波动范围）。旧 4-bit+8-bit 完整归档保留在 [outputs/mnist_rotating_comparison/results_full/](outputs/mnist_rotating_comparison/results_full/) 便于对照。

---

## 五、复现、校验与边界

环境：Python 3.12.7、PyTorch 2.7.1、NumPy 1.26.4、torchvision 0.22.1、scikit-learn 1.5.1。

### 1. 运行离线单元测试（无需下载 MNIST）

```powershell
pytest experiments/relation_research/test_stateless_8bit.py experiments/relation_research/test_rotating_comparison.py -q --import-mode=importlib
```

### 2. 运行 300 轮主协议（默认 ≤100 轮，300 轮需 `--allow-full`）

```powershell
./Start-Stateless300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> [-Output <EMPTY_DIR>] [-Resume]
```

或直接调用模块：

```powershell
python -B -m experiments.relation_research.stateless_8bit_study `
  --allow-full --rounds 300 --jobs 4 --rotation-period 10 `
  --seeds 1501,1502 --partitions iid,dirichlet_0.1 `
  --data-dir <MNIST_DATA_ROOT> --output <EMPTY_OUTPUT_DIR>
```

### 3. 归档校验与重绘图（不启动训练）

```powershell
python -B -m experiments.relation_research.verify_stateless_archive --results outputs/mnist_stateless_8bit/results_full
python -B -m experiments.relation_research.plot_stateless_comparison --stateless outputs/mnist_stateless_8bit/results_full --baselines outputs/mnist_rotating_comparison/results_full
```

### 4. 适用范围与证据边界

- **无标签数据适用性**：本协议训练全程不依赖标签，适用于无标签联邦聚类；迁移到非 28×28 图像或表格数据时，只需将五视图 1 像素平移替换为对应模态的轻量扰动/原特征构图，并将未知类别数 $`K`$ 设为原型数。
- **实验边界**：当前实证仅覆盖 MNIST、单层异宽 MLP、每划分 2 颗种子与同步可靠内存模拟；轮换 `Hetero-SSFL` 采用完整 512×512 核迁移（若改按需 64×64 核块迁移其流量会下降）。不据此宣称统计显著性或真实故障容错验证。

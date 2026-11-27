# 联邦公共伪簇与异构跨端关系蒸馏（MNIST）

本仓库研究**异构客户端（编码器宽度 128 / 256、样本容量 250 / 500 / 750）**在**单条 300 轮轨迹应用层通信量严格小于 120 MB** 约束下的无标签联邦聚类方法。

当前确定的最佳方法为 **ESD 启发双通道关系蒸馏（`qflesd_1e3_peers`）**，入口为 [`experiments/relation_research/validated_distill.py`](experiments/relation_research/validated_distill.py)（`--family esd`），核心实现见 [`experiments/relation_research/qflesd_ablation.py`](experiments/relation_research/qflesd_ablation.py) 与 [详细方法文档](docs/METHOD.md)。

- **300 轮四案例均值（1501 / 1502 × IID / Dirichlet α=0.1）**：编码器 KMeans ACC **43.83%**，相对同配置 0 字节纯本地对照（`esd_self` 42.72%）净提升 **+1.10 pp**，平均最差客户端 ACC 由 34.13% 提升至 **39.94%（+5.81 pp）**；显著优于外部基线 **Hetero-SSFL**（40.17%，148.01 MB）与 **FedMKD**（40.50%，2,138.78 MB）。
- **通信开销**：单条 300 轮六客户端轨迹实际均值 **94.45 MB**（严格数学上界 **94,835,510 B ≈ 94.84 MB < 120 MB**）。
- **已知边界**：该方法在 IID 上提升显著（54.43% vs Self 50.67%，+3.75 pp），但在极端 Non-IID（Dirichlet α=0.1）下仍存在局部负迁移（33.23% vs Self 34.78%，−1.55 pp，主要集中在 `1502 Non-IID`）。此前探索的多种改进变体（NormExp、公共 KMeans、私有投影、优化器解耦、支持度重标定等）及失败结论均已完整记录。

---

## 一、实验场景与统一评估口径

| 项目 | 设定 |
| --- | --- |
| 数据集与公共集 | MNIST（28×28 展平至 784 维，归一化到 `[0, 1]`）；预置共同排序的 **512 张无标签公共图**；测试集 **2,000 张**；聚类数 $K=10$ |
| 客户端异构性 | 6 个 CPU 客户端；编码器隐藏宽度 `[128, 128, 128, 256, 256, 256]`；私有样本容量 `[250, 500, 750, 250, 500, 750]` |
| 数据划分与种子 | IID 与容量约束 Dirichlet $\alpha=0.1$；主实验固定随机种子 `1501, 1502`（短程复核额外使用 `1503–1508`） |
| 模型结构 | `GraySSLModel`：单层编码器 $h = \operatorname{ReLU}(W_e x + b_e)$，$z = h / \|h\|_2$；各端独立私有线性解码器 $\hat{x} = \sigma(W_d h + b_d)$ 与线性聚类头（外部基线额外使用 projector / predictor，无原生聚类头） |
| 评估方式 | **无标签训练，标签仅用于事后评估**：在各客户端当前**私有特征**上拟合 KMeans（`n_init=3, max_iter=100, random_state=seed+101*client`），预测 2,000 张测试图并计算 Hungarian 聚类 ACC / NMI / ARI；同时报告各端均值与最差客户端 ACC |
| 通信口径 | 单机同步内存序列化（客户端 0 兼任聚合者），计入全部应用层报文头与载荷（上行 + 下行）；预置公共图、底层网络栈与重传不计入 |

---

## 二、当前最佳方法具体实现（`qflesd_1e3_peers`）

完整代码见 [`experiments/relation_research/qflesd_ablation.py`](experiments/relation_research/qflesd_ablation.py) 与 [`experiments/relation_research/validated_distill.py`](experiments/relation_research/validated_distill.py)，不依赖任何私有图像、模型参数或跨端簇编号对齐。

### 1. 初始化（第 0 轮）

- 无自编码器预训练（`ae_epochs=0`）。每个客户端 $c \in \{0,\dots,5\}$ 各自初始化编码器 $f_c$、解码器 $g_c$、线性头 $h_c$，并复制一份不求梯度的 **EMA 键编码器** $\tilde{f}_c \leftarrow f_c$。
- 各端在初始私有特征上做一次 KMeans，所得私有伪标签 $y_c^{\text{init}}$ 在全训练期间固定（仅用于监督 detached 的原生头，不回传编码器）。
- 各端维护 3 个优化器：私有重建 `Adam(enc+dec, lr=1e-3)`、原生头 `SGD(head, lr=0.1)`、公开蒸馏 `Adam(enc, lr=1e-3)`。
- 预先按共享种子生成固定 256 条公共匹配边集合 $E$（`ScoreProtocol` 建链开销 **11,510 B**）。

### 2. 每轮运行步骤（第 $t=1,\dots,300$ 轮）

1. **私有自编码与原生头更新**
   - 客户端 $c$ 在本地私有数据 $X_c^{\text{priv}}$ 上按 batch=64 遍历 1 个 epoch：
     $$\mathcal{L}_{\text{priv}}^{(c)} = \operatorname{MSE}\bigl(\sigma(g_c(h)),\, x\bigr) + \operatorname{CE}\bigl(h_c(\operatorname{sg}(z)),\, y_c^{\text{init}}\bigr)$$
   - 其中 $h = \operatorname{ReLU}(W_{e,c} x + b_{e,c})$，$z = h/\|h\|_2$，`sg` 表示 `detach()`，因此仅重建损失更新编码器与解码器，原生头不影响编码器表征。

2. **私有 KMeans 软归属刷新与 4-bit 固定边上传**
   - 每 5 轮（$t \equiv 1 \pmod 5$）在当前私有特征上重拟合 KMeans 中心 $\{\mu_{c,k}\}_{k=1}^{10}$ 与温度 $\tau_c$，其余轮次复用缓存中心。
   - 计算 512 张公共图的软归属 $q_{c,i} = \operatorname{softmax}(-\|z_{c,i}-\mu_{c,\cdot}\|_2^2 / \tau_c)$，对固定 256 条边 $(u,v)\in E$ 计算软共簇值 $r_{c,uv} = q_{c,u}^\top q_{c,v}$，量化为 4-bit 整数（`0..15`），通过 `ScoreProtocol` 自适应全量/差分编码上传并由聚合者汇总（含学生自身、六端等权平均），得到固定边目标 $\bar{r}_{uv} \in [0,1]$。

3. **轮换稠密候选图与 8-bit 双通道上传**
   - 每轮按确定性随机种子 `[seed, 4823, t]` 将 512 张公共图随机切分为 256 个查询 $Q_t$ 与 256 个候选池，每个查询对应 112 个轮换候选 $C_t(i)$（每轮共 $256 \times 112 = 28,672$ 条查询-候选关系）。
   - 各端上传：
     - 8-bit 量化余弦相似度矩阵 $S_c^{\cos} \in \{0,\dots,255\}^{256\times 112}$（由 $\operatorname{clip}(z_{c,i}^\top z_{c,j}, -1, 1)$ 线性映射到 `0..255`）；
     - 8-bit 量化公共软归属矩阵 $Q_c \in \{0,\dots,255\}^{512\times 10}$。

4. **聚合方式：先指数后跨端平均再行归一化（排除学生自身）**
   - 聚合者解码各端余弦分数 $s_{c,ij}^{\cos} \in [-1,1]$ 与行归一软归属 $\hat{q}_{c,i}$，重构本地软共簇矩阵 $s_{c,ij}^{\text{co}} = \hat{q}_{c,i}^\top \hat{q}_{c,j}$。
   - 设温度 $\tau = 0.1$，各端在两个通道上先计算移位指数证据：
     $$E_{c,ij}^{\cos} = \exp\!\left(\frac{s_{c,ij}^{\cos} - 1}{\tau}\right), \qquad E_{c,ij}^{\text{co}} = \exp\!\left(\frac{s_{c,ij}^{\text{co}} - 1}{\tau}\right)$$
   - 为学生 $c$ 聚合**其余 5 个对端** $j \neq c$（**先平均指数证据，再按行归一化，最后两通道等权混合**）：
     $$A_{c,ij} = \frac{1}{5}\sum_{j\neq c} E_{j,ij}^{\cos}, \qquad B_{c,ij} = \frac{1}{5}\sum_{j\neq c} E_{j,ij}^{\text{co}}$$
     $$P_{c,ij} = \frac{1}{2}\frac{A_{c,ij}}{\sum_{m} A_{c,im}} + \frac{1}{2}\frac{B_{c,ij}}{\sum_{m} B_{c,im}}$$
   - 将 $P_c$ 按行除以行最大值后量化为 8-bit（`256×112`）下发给学生 $c$，学生解码后再做一次行归一化得到教师分布 $\hat{P}_c$。（纯本地对照 `esd_self` 仅用自身 $j=c$ 且固定边仅用本端 4-bit 码，严格 **0 字节** 通信。）

5. **客户端公开关系蒸馏（4 步小批次 Adam + EMA 键编码器）**
   - 将 256 个查询均分为 4 组（每步 64 个查询）；固定 256 条边中本轮抽样的 128 条边（每批 64 条）循环复用 2 遍，共执行 4 步 `Adam(lr=1e-3)` 更新。
   - 每步先以动量 0.99 更新键编码器：$\tilde{f}_c \leftarrow 0.99\,\tilde{f}_c + 0.01\,f_c$，对当前涉及公共样本计算在线查询特征 $z_i = f_c(x_i)$ 与动量候选特征 $\tilde{z}_j = \tilde{f}_c(x_j)$。
   - **客户端公开训练目标**：
     $$\mathcal{L}_{\text{pub}}^{(c)} = \underbrace{\frac{1}{|B_E|}\sum_{(u,v)\in B_E}\Bigl[\bar{r}_{uv}(1 - z_u^\top z_v) + (1-\bar{r}_{uv})\max(0,\, z_u^\top z_v - 0.5)^2\Bigr]}_{\text{4-bit 固定边软对比损失}} + \underbrace{\operatorname{KL}\!\left(\hat{P}_c \,\Big\|\, \operatorname{softmax}\!\left(\frac{z_i^\top \tilde{z}_j}{\tau}\right)\right)}_{\text{稠密双教师关系蒸馏损失（batchmean）}}$$

### 3. 精确应用层通信预算构成（300 轮）

每条 6 客户端轨迹（客户端 0 作为聚合者不产生网络收发，其余 5 端收发）：
- 建链固定开销：`11,510 B`
- 每轮稠密双教师：`5 × [ (16 + 256×112) 余弦上行 + (16 + 512×10) 软归属上行 + (16 + 256×112) 教师下行 ] = 312,560 B/轮`
- 每轮 4-bit 固定边（全量最坏上界）：`3,520 B/轮`（实际因差分编码略低，约 2,200 B/轮）
- **300 轮严格上界**：`11,510 + 300 × (312,560 + 3,520) = 94,835,510 B`（≈ 94.84 MB）；**实测均值**：`94,452,880 B`（≈ 94.45 MB）。

---

## 三、已完成 300 轮完整对照实验结果

完整归档见 [`outputs/mnist_esd_distillation/results_full/`](outputs/mnist_esd_distillation/results_full/)（五方法 20 条 300 轮轨迹、SHA256 回执与对比图）及 [`outputs/mnist_esd_distillation/esd_4method_full/`](outputs/mnist_esd_distillation/esd_4method_full/)。所有方法在同一案例下使用完全相同的初始编码器与输入数据（SHA 校验通过）。

### 1. 第 300 轮总体对照（1501 / 1502 × IID / Non-IID 四案例均值）

| 方法 | 总体 ACC (%) | IID ACC (%) | Non-IID ACC (%) | 平均最差端 (%) | 全局最低端 (%) | NMI | ARI | 单轨迹平均通信 | 满足 <120 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `esd_self`（0 字节纯本地） | 42.72 | 50.67 | 34.78 | 34.13 | 21.70 | 0.4130 | 0.2760 | 0.00 MB | 是 |
| **`qflesd_1e3_peers`（最佳 ESD）** | **43.83** | **54.43** | 33.23 | **39.94** | 25.50 | 0.4049 | **0.2843** | **94.45 MB** | **是** |
| `normexp_peers`（公平性消融） | 43.18 | 52.71 | 33.65 | 39.71 | **28.20** | 0.4050 | 0.2786 | 94.45 MB | 是 |
| 历史旧稠密双教师（SGD，`mnist_dense_teacher`） | 42.58 | 52.01 | 33.15 | 32.61 | 16.05 | — | — | 94.44 MB | 是 |
| `Hetero-SSFL`（外部基线） | 40.17 | 45.13 | **35.22** | 35.19 | 24.95 | 0.3610 | 0.2344 | 148.01 MB | 否（243 轮达预算，ACC 40.09%） |
| `FedMKD`（外部基线） | 40.50 | 48.71 | 32.28 | 31.25 | 17.15 | 0.3580 | 0.2267 | 2,138.78 MB | 否（16 轮达预算，ACC 39.85%） |

### 2. 第 300 轮逐案例明细（均值 ACC / 最差客户端 ACC）

| 方法 | `1501 IID` | `1501 Non-IID` | `1502 IID` | `1502 Non-IID` |
| --- | ---: | ---: | ---: | ---: |
| `esd_self` | 51.23% (44.25%) | 34.09% (21.70%) | 50.12% (48.00%) | **35.46%** (22.55%) |
| **`qflesd_1e3_peers`** | **58.63% (57.45%)** | 35.31% (29.00%) | 50.23% (**47.80%**) | 31.15% (25.50%) |
| `normexp_peers` | 55.16% (53.85%) | 35.11% (29.05%) | **50.27%** (47.75%) | 32.20% (**28.20%**) |
| `Hetero-SSFL` | 45.05% (42.00%) | **36.96% (31.45%)** | 45.20% (42.35%) | 33.47% (24.95%) |
| `FedMKD` | 47.98% (43.40%) | 32.14% (20.15%) | 49.43% (44.30%) | 32.42% (17.15%) |

### 3. 300 轮全流程对比图

![300 轮五方法 ACC 与通信曲线](outputs/mnist_esd_distillation/results_full/comparison_curves.png)

![300 轮五方法最终对比](outputs/mnist_esd_distillation/results_full/comparison_final.png)

> 补充验证（短程 60 轮新种子 `1505 / 1506` Non-IID，见 [`outputs/relation_research_screens/distill60_seeds1505_1506/curves.csv`](outputs/relation_research_screens/distill60_seeds1505_1506/curves.csv)）：`qflesd_1e3_peers` 相对同算法 `self` 分别提升 **+1.62 pp / +2.14 pp**，最差端提升 **+4.90 pp / +3.85 pp**。

---

## 四、已验证不可行 / 不建议替换主方法的方向汇总

以下方向均经过严格的**同算法 0 字节 Self 对照**（及必要时的 `shuffled` 负对照与 100 轮/300 轮长程复核），代码与实验曲线均已归档，明确记录其失败原因以避免重复踩坑（详阅 [`experiments/relation_research/RESEARCH_LOG.md`](experiments/relation_research/RESEARCH_LOG.md)）：

| 探索方向 | 代码入口 | 证据目录 | 关键结果 | 淘汰原因 |
| --- | --- | --- | --- | --- |
| **NormExp 指数归一化 + 无监督可靠度加权** | [`poe_distill.py`](experiments/relation_research/poe_distill.py)、[`normalization_study.py`](experiments/relation_research/normalization_study.py) | [`results_full/summary.csv`](outputs/mnist_esd_distillation/results_full/summary.csv) | 100 轮曾领先旧 ESD +1.20 pp；但 **300 轮回落至 43.18%（−0.64 pp vs 旧 ESD）**，IID 损失 −1.71 pp，Non-IID 仍落后 Self −1.12 pp | 存在短程有效、长程衰减（200–300 轮增益转负）；仅把全局最弱端从 25.5% 提到 28.2%，不足以替代主方法 |
| **纯共簇通道（co-only）与纯余弦通道（cos-only）** | [`run.py`](experiments/relation_research/run.py)、[`zcos_distill.py`](experiments/relation_research/zcos_distill.py)、[`calibrated_support_study.py`](experiments/relation_research/calibrated_support_study.py) | [`calibrated_support50_screen/curves.csv`](outputs/relation_research_screens/calibrated_support50_screen/curves.csv) | co-only 100 轮 1502 Non-IID −1.53 pp、新种子 1504 −3.53 pp；cos-only 50 轮总体 43.07%（**−1.74 pp vs 旧 ESD**，最差端 −5.51 pp） | 两通道互补：去掉几何通道在 Non-IID 失稳，去掉共簇通道虽提升离线 Top-5 近邻精度但严重削弱在线全局簇分离推力 |
| **周期 int8 全局学生同步** | [`compressed_flesd.py`](experiments/relation_research/compressed_flesd.py) | `RESEARCH_LOG.md` | 50 轮 `1502 IID` 大幅退化 **−7.52 pp** | 异构宽度与非对齐私有子空间下强制同步学生破坏表征 |
| **公共集拟合 KMeans 教师** | [`private_preserving_study.py`](experiments/relation_research/private_preserving_study.py) | [`private_preserving50_screen/curves.csv`](outputs/relation_research_screens/private_preserving50_screen/curves.csv) | 50 轮 Non-IID 绝对值升至 38.03%，但对应 **同算法 Self 高达 39.20%（peers 反降 −1.17 pp）**，且 IID 跌至 52.13% | 属于本地教师拟合改变导致的“假跨端提升”，真实跨端净收益为负 |
| **私有 MSE 实际位移切向投影（类 PCGrad）** | [`private_preserving_study.py`](experiments/relation_research/private_preserving_study.py) | [`private_preserving50_screen/curves.csv`](outputs/relation_research_screens/private_preserving50_screen/curves.csv) | 50 轮总体 −0.08 pp，Non-IID 弱于 Self；87%–97% 更新触发投影但步长仅减 3%–6%，有限步私有 probe MSE 仍平均上升 $\approx 10^{-5}$ | 一阶小批次切向投影不保证有限步私有目标下降，也无法缓解语义冲突 |
| **公开更新后 Decoder-Only 私有修复 / Adam 动量解耦（$\beta_1=0$）** | [`optimizer_compatibility_study.py`](experiments/relation_research/optimizer_compatibility_study.py) | [`optimizer_compatibility50_screen/curves.csv`](outputs/relation_research_screens/optimizer_compatibility50_screen/curves.csv) | Decoder-only 修复 100% 降低私有 MSE（约 −0.0012），但总体 ACC 反降 −0.75 pp；公/私 $\beta_1=0$ 在 Non-IID 均弱于同算法 Self | **私有重建兼容 ≠ 语义聚类兼容**，保护 AE 重建误差并不保护可分聚类流形 |
| **私有特征支持度感知门控（`radius95` 与重标定 5-NN / AE 重建生存分位 `knn_anchor`）** | [`coverage_aware_study.py`](experiments/relation_research/coverage_aware_study.py)、[`calibrated_support_study.py`](experiments/relation_research/calibrated_support_study.py) | [`calibrated_support100_1501_1502/curves.csv`](outputs/relation_research_screens/calibrated_support100_1501_1502/curves.csv) | 旧 `radius95` 对未见类仍打 0.86–0.93 分几乎无过滤；重标定 5-NN 生存分位（AUC 0.76–0.91）+ 自适应门控 `knn_anchor` 50 轮略胜 +0.44 pp，但 **100 轮被旧 ESD 反超（44.97% vs 45.62%，−0.65 pp；最差端 −2.77 pp）** | 离线教师近邻精度提升（+1.84 / +3.84 pp）未转化为 100 轮在线聚类优势；削弱 co 通道与本端锚定同样损失强 IID 收敛与弱端拉升 |
| **谱伪簇离线核读出 / 软路由 / 三头公共监督** | [`kernel_prototypes.py`](experiments/relation_research/kernel_prototypes.py)、[`offline_router.py`](experiments/relation_research/offline_router.py)、[`mnist_pseudocluster_heads/run.py`](experiments/mnist_pseudocluster_heads/run.py) | [`mnist_pseudocluster_heads/results_full/heads.csv`](outputs/mnist_pseudocluster_heads/results_full/heads.csv) | 核 RBF 在 100 轮 3/4 案例转负；三头方案第 300 轮跨端头相对原生头 −0.25 pp（114.15 MB） | 读出头改动不改善编码器表征，且长程稳定性不足 |

---

## 五、历史已归档前置实验

| 实验 | 归档结果 | 说明 |
| --- | --- | --- |
| 量化软教师 | [`outputs/mnist_soft_teacher/results_full/paired.csv`](outputs/mnist_soft_teacher/results_full/paired.csv) | 比较 1、4、8、16 bit 软共簇教师质量、收益与字节 |
| 锚点蒸馏 | [`outputs/mnist_anchor_bc/results_full/paired.csv`](outputs/mnist_anchor_bc/results_full/paired.csv) | 第 300 轮跨端锚点相对自身锚点平均 −0.89 pp |
| 稠密双教师（原 SGD 版） | [`outputs/mnist_dense_teacher/results_full/paired.csv`](outputs/mnist_dense_teacher/results_full/paired.csv) | 第 300 轮跨端 42.58% vs 自身 42.14%（+0.44 pp），94.44 MB |
| 公共伪簇质量审计 | [`outputs/mnist_public_cluster_audit/results_full/clusters.csv`](outputs/mnist_public_cluster_audit/results_full/clusters.csv) | 第 250 轮跨端相对自身 ARI 0.207 → 0.270、NMI 0.445 → 0.518 |
| 伪簇监督三头 | [`outputs/mnist_pseudocluster_heads/results_full/heads.csv`](outputs/mnist_pseudocluster_heads/results_full/heads.csv) | 第 300 轮跨端头相对本端头 +0.06 pp、相对原生头 −0.25 pp（114.15 MB） |

另附冷启动、外部基线、关系信号强度、私有 KMeans 教师和教师刷新等历史正式结果（原字节完整保留于 `outputs/`）。

---

## 六、复现与运行

运行环境：Python 3.11+（主实验验证环境为 Python 3.12.7、NumPy 1.26.4、PyTorch 2.7.1、torchvision 0.22.1、scikit-learn 1.5.1、SciPy 1.13.1、threadpoolctl 3.5.0、matplotlib 3.9.2）。

### 1. 运行单元测试

```powershell
pytest experiments/relation_research/ -q --import-mode=importlib
```

### 2. 短程验证（默认 ≤100 轮，防误触发长训练）

```powershell
python -B -m experiments.relation_research.validated_distill `
  --family esd --rounds 50 --jobs 4 `
  --data-dir <MNIST_DATA_ROOT> `
  --output <EMPTY_OUTPUT_DIR>
```

### 3. 完整 300 轮主实验与外部对照（需显式 `--allow-full`）

```powershell
python -B -m experiments.relation_research.validated_distill `
  --family esd --allow-full --rounds 300 --jobs 4 `
  --external-baselines Hetero-SSFL,FedMKD `
  --data-dir <MNIST_DATA_ROOT> `
  --output <EMPTY_OUTPUT_DIR>
```

> 说明：`--data-dir` 应指向包含 `MNIST/raw` 的父目录（即 `data` 根目录）；支持 `--resume` 跳过已通过 SHA 校验的完整轨迹；如需同时对比 NormExp 消融，可将 `--family esd` 改为 `--family normexp --include-esd`。

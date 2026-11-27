# 异构联邦跨端关系蒸馏方法说明（ESD 启发双通道协议）

本文对应当前最佳方法实现 [`experiments/relation_research/qflesd_ablation.py`](../experiments/relation_research/qflesd_ablation.py) 与统一验证入口 [`experiments/relation_research/validated_distill.py`](../experiments/relation_research/validated_distill.py)，同时保留历史三头/双教师协议说明以便对照。

## 1. 场景、模型与初始化

- **客户端与数据**：6 个客户端在 CPU 上串行模拟，客户端 0 兼任同步聚合者。编码器隐藏宽度为 `[128, 128, 128, 256, 256, 256]`，私有样本容量为 `[250, 500, 750, 250, 500, 750]`。划分覆盖 IID 与容量约束 Dirichlet $\alpha=0.1$，随机种子为 `1501, 1502`。公共数据集为预置且共同排序的 512 张无标签 MNIST 图像；评估集为 2,000 张 MNIST 测试图像，$K=10$。
- **网络结构**：每个客户端维护编码器 $f_c(x) = \operatorname{Normalize}(\operatorname{ReLU}(W_{e,c} x + b_{e,c}))$、私有解码器 $g_c(h) = \sigma(W_{d,c} h + b_{d,c})$、原生线性头 $h_c(z)$ 及一份无梯度的 EMA 键编码器 $\tilde{f}_c$（初始化为 $f_c$ 的深拷贝）。无自编码器预训练（`ae_epochs=0`）。
- **固定私有伪标签**：第 0 轮在各端初始私有特征上执行一次 KMeans（`n_init=3, max_iter=100, random_state=seed+101*c`），所得私有伪标签 $y_c^{\text{init}}$ 全程固定。
- **优化器配置**：
  - 私有重建：`Adam(enc + dec, lr=1e-3)`
  - 原生聚类头：`SGD(head, lr=0.1)`
  - 公开关系蒸馏：`Adam(enc, lr=1e-3)`

## 2. 双通道知识表示与序列化

设第 $t$ 轮公共样本 $x_i$ 在客户端 $c$ 的单位化特征为 $z_{c,i}$。每 5 轮（$t \equiv 1 \pmod 5$）在客户端 $c$ 当前私有特征上重拟合 KMeans 中心 $\{\mu_{c,k}\}_{k=1}^{10}$ 及温度 $\tau_c$，其余轮次复用中心；每轮重新计算公共特征及软归属：

$$q_{c,i,k} = \frac{\exp(-\|z_{c,i}-\mu_{c,k}\|_2^2 / \tau_c)}{\sum_{k'=1}^{10}\exp(-\|z_{c,i}-\mu_{c,k'}\|_2^2 / \tau_c)}.$$

1. **4-bit 固定边通道（256 条固定匹配边 $E$）**：客户端计算边 $(u,v)\in E$ 的软共簇值 $r_{c,uv} = q_{c,u}^\top q_{c,v}$，量化到 `0..15` 后经 `ScoreProtocol` 自适应全量/差分编码上传。聚合者对 6 端（含学生自身）求均值，得到固定边目标 $\bar{r}_{uv}$。
2. **8-bit 稠密轮换双教师通道**：每轮按确定性种子 `[seed, 4823, t]` 将 512 张公共图切为 256 个查询 $Q_t$ 与 256 个候选池，每查询配 112 个轮换候选 $C_t(i)$。非聚合端（客户端 1–5）分别上传：
   - 8-bit 量化余弦矩阵 `(256, 112)`（报文类型 `kind=1`，含 16B 头共 28,688 B）；
   - 8-bit 量化软归属矩阵 `(512, 10)`（报文类型 `kind=2`，含 16B 头共 5,136 B）。

## 3. 聚合方式（先指数后平均再行归一化）

聚合者解码各端余弦分数 $s_{c,ij}^{\cos} \in [-1,1]$ 与行归一软归属 $\hat{q}_{c,i}$，计算软共簇分数 $s_{c,ij}^{\text{co}} = \hat{q}_{c,i}^\top \hat{q}_{c,j}$。取温度 $\tau = 0.1$，先对各端做指数映射：

$$E_{c,ij}^{\cos} = \exp\!\left(\frac{s_{c,ij}^{\cos}-1}{\tau}\right), \qquad E_{c,ij}^{\text{co}} = \exp\!\left(\frac{s_{c,ij}^{\text{co}}-1}{\tau}\right).$$

对每个学生 $c$，排除其自身并在其余 5 个对端上先平均指数证据，再按查询行归一化，最后等权混合两通道：

$$A_{c,ij} = \frac{1}{5}\sum_{j\neq c} E_{j,ij}^{\cos}, \qquad B_{c,ij} = \frac{1}{5}\sum_{j\neq c} E_{j,ij}^{\text{co}},$$

$$P_{c,ij} = \frac{1}{2}\frac{A_{c,ij}}{\sum_{m=1}^{112} A_{c,im}} + \frac{1}{2}\frac{B_{c,ij}}{\sum_{m=1}^{112} B_{c,im}}.$$

随后将 $P_c$ 按行除以行最大值并量化为 8-bit `(256, 112)` 下发给学生 $c$（报文类型 `kind=3`，含 16B 头共 28,688 B），学生解码后按行归一化为教师分布 $\hat{P}_c$。

## 4. 每轮训练时序与客户端目标

1. **私有更新**：按 batch=64 遍历本地私有数据 1 个 epoch，最小化重建 MSE + detached 原生头 CE，更新编码器、解码器与原生头。
2. **教师编码与交换**：按 5 轮周期刷新或复用私有 KMeans，上传 4-bit 固定边和 8-bit 余弦/软归属，聚合者构建并下发排除自身的教师分布 $\hat{P}_c$。
3. **4 步公开关系蒸馏**：每轮从 256 条固定边中采样 128 条（分 2 批，每批 64 条），将 256 个查询均分为 4 批（每批 64 个查询），执行 4 步 `Adam(lr=1e-3)`（固定边 2 批循环复用 2 次）。每步先更新 EMA 键编码器 $\tilde{f}_c \leftarrow 0.99\,\tilde{f}_c + 0.01\,f_c$，再以学生在线特征 $z$ 与动量候选特征 $\tilde{z}$ 计算：

$$\mathcal{L}_{\text{pub}}^{(c)} = \frac{1}{64}\sum_{(u,v)\in B_E}\Bigl[\bar{r}_{uv}(1 - z_u^\top z_v) + (1-\bar{r}_{uv})\max(0,\, z_u^\top z_v - 0.5)^2\Bigr] + \operatorname{KL}\!\left(\hat{P}_c \,\Big\|\, \operatorname{softmax}\!\left(\frac{z_i^\top \tilde{z}_j}{0.1}\right)\right).$$

> 注：本方案借鉴了 FLESD 的“先指数后跨端聚合”与动量键编码器思想，但适配为单层异构 MLP/AE 与无 FIFO 队列的 4-bit + 8-bit 双通道关系蒸馏，不宣称是原论文 InfoNCE 架构的完整复现。

## 5. 对照设计与评估口径

- **纯本地对照（`esd_self`）**：完全相同的本地重建、EMA 与 4 步 Adam 更新，但固定边与稠密教师均只取客户端自身，通信严格 **0 字节**，用于剥离纯本地优化红利、准确度量跨端净增益。
- **打乱负对照（`*_shuffled`）**：传输完全一致的报文，但在学生消费前随机置换查询-教师行对应关系与固定边目标，验证收益来自真实跨端语义而非正则化噪声。
- **外部基线（[`external_controls.py`](../experiments/relation_research/external_controls.py)）**：保留原 `Hetero-SSFL` 与 `FedMKD` 算法与无损 `CompactWire` 通信统计，统一为相同的私有特征 KMeans 测试集评估口径；因外部基线在 300 轮中分别消耗 148.01 MB 与 2,138.78 MB（超出 120 MB 预算），除 300 轮全量结果外，额外记录其跨越 120 MB 前最后一次可负担轮次的实测 ACC（分别为第 243 轮与第 16 轮）。
- **历史方案说明**：原三头伪簇监督（[`mnist_pseudocluster_heads/run.py`](../experiments/mnist_pseudocluster_heads/run.py)）和旧 SGD 稠密双教师（[`mnist_dense_teacher/run.py`](../experiments/mnist_dense_teacher/run.py)）源码及归档结果均完整保留在仓库中。

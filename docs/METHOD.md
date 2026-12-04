# 无状态单 8-bit 轮换聚合关系蒸馏：共用实现与两种排序方案

当前主协议统一入口：[stateless_8bit_study.py](../experiments/relation_research/stateless_8bit_study.py)，离线单测见 [test_stateless_8bit.py](../experiments/relation_research/test_stateless_8bit.py)，近邻投票与无损包编解码复用 [pair_graph_teacher.py](../experiments/relation_research/pair_graph_teacher.py)、[dense_wire.py](../experiments/relation_research/dense_wire.py) 和 [rotating_transport.py](../experiments/relation_research/rotating_transport.py)。此前带 4-bit `ScoreProtocol` 固定边通道的历史轮换版本完整保留在 [HISTORICAL_ROTATING_4BIT_METHOD.md](HISTORICAL_ROTATING_4BIT_METHOD.md) 与 [rotating_comparison.py](../experiments/relation_research/rotating_comparison.py)。

## 1. 目标、场景与标记

目标是在可接受的精度折中下，利用无状态的临时轮换聚合节点，降低**数据/容量异构、同族不同宽度模型**在无标签联邦聚类中的**网络总字节、单节点累计负担与单轮突发峰值**。

- **客户端与异构性**：6 个 CPU 客户端 $`c\in\{0,\ldots,5\}`$；编码器隐藏宽度 $`(128,128,128,256,256,256)`$；私有样本容量 $`(250,500,750,250,500,750)`$。
- **数据与评估**：MNIST 灰度图展平为 784 维并除以 255；预置共同排序的 512 张无标签公共图 $`X^{\mathrm{pub}}`$；测试集 2,000 张；聚类数 $`K=10`$。正式长程比较覆盖种子 `1501, 1502`、IID 与容量约束 Dirichlet $`\alpha=0.1`$，各 300 轮。
- **无标签训练边界**：真实类别不参与任何本地损失、教师聚合、近邻排序或通信，只用于构造可控 Non-IID 划分与事后评估。协议不传模型权重、不对齐端内簇编号、不维护服务端全局神经网络。

## 2. 共用初始化与私有训练

每端在线编码器、线性解码器与原生线性头定义为：

$$
h_c(x)=\mathrm{ReLU}(W_cx+b_c),\qquad z_c(x)=\frac{h_c(x)}{\max(\lVert h_c(x)\rVert_2,10^{-12})}
$$

$$
\widehat{x}_c=\sigma(D_ch_c+d_c),\qquad \ell_c=H_c\operatorname{sg}(z_c)+b_c^{\mathrm{head}}
$$

其中 $`\operatorname{sg}(\cdot)`$ 表示梯度截断（`detach()`）。无自编码器预训练（`ae_epochs=0`）。第 0 轮在各端初始私有特征上拟合一次 KMeans，所得伪标签 $`y_c^0`$ 全程固定用于监督原生头；EMA 键编码器 $`\widetilde f_c`$ 初始化为在线编码器的深拷贝（仅编码器参数，不求梯度）。

每轮开始时，客户端 $`c`$ 按 batch = 64 遍历本地私有数据 1 个 epoch，最小化：

$$
L_c^{\mathrm{priv}}=\operatorname{MSE}(\widehat{x}_c,x)+\operatorname{CE}(\ell_c,y_c^0)
$$

重建损失由 `Adam(encoder + decoder, lr = 1e-3)` 优化，原生头由 `SGD(head, lr = 0.1)` 优化。因头部输入已截断梯度，原生头不影响编码器表征。

## 3. 共用单 8-bit 软归属上传与双目标派生（无 4-bit 冗余）

预置由共享种子确定的 256 条固定公共匹配边 $`E`$（`make_matching(512, seed)`，与轮换候选图同属确定性共享调度，无需建链或切主重注册）。每 5 轮（$`t\equiv1\pmod{5}`$）在当前私有特征上重拟合 KMeans 中心 $`\{\mu_{c,k}\}_{k=1}^{10}`$ 与温度 $`\tau_c`$，其余轮次复用中心与温度：

$$
\tau_c=\max\left(\frac{\operatorname{median}_{x\in X_c^{\mathrm{priv}}}[d_2(x)-d_1(x)]}{\log 4},\,10^{-8}\right)
$$

$$
q_{c,u,k}=\frac{\exp(-\lVert z_{c,u}-\mu_{c,k}\rVert_2^2/\tau_c)}{\sum_{\ell=1}^{10}\exp(-\lVert z_{c,u}-\mu_{c,\ell}\rVert_2^2/\tau_c)}
$$

其中 $`d_1(x),d_2(x)`$ 为私有特征到最近与次近中心的平方欧氏距离。每轮按共享种子 `[seed, 4823, t]` 将 512 张公共图切为 256 个查询与 256 个候选池，每查询配 112 个轮换候选 $`C_t(u)`$（共 28,672 条关系）。

**非聚合端（$`c\ne a_t`$）每轮仅上传一次 8-bit 软归属矩阵与 8-bit 余弦矩阵**（彻底移除原 4-bit `ScoreProtocol` 上行）：

$$
b_{c,uv}^{\cos}=\operatorname{round}\left[127.5\bigl(\operatorname{clip}(z_{c,u}^{\top}z_{c,v},-1,1)+1\bigr)\right],\qquad b_c^{\cos}\in\{0,\ldots,255\}^{256\times112}
$$

$$
b_{c,u,k}^{q}=\operatorname{round}(255\,q_{c,u,k}),\qquad b_c^{q}\in\{0,\ldots,255\}^{512\times10}
$$

临时聚合节点 $`a_t`$ 解码全部 6 端（含自身）的余弦分数 $`s_{j,uv}^{\cos}=b_{j,uv}^{\cos}/127.5-1`$ 与行归一化软归属 $`\widehat q_j`$（全零行回退均匀分布），**从同一份 8-bit 软归属同时派生两类监督目标**：

1. **稠密双通道 ESD 教师（排除学生自身，$`\tau=0.1`$）**：令 $`s_{j,uv}^{\mathrm{co}}=\widehat q_{j,u}^{\top}\widehat q_{j,v}`$，先指数、再跨其余 5 端平均、再按查询行归一化、最后两通道等权混合：

$$
\begin{aligned}
A_{c,uv}&=\tfrac15\sum_{j\ne c}\exp\left(\frac{s_{j,uv}^{\cos}-1}{0.1}\right),\\
B_{c,uv}&=\tfrac15\sum_{j\ne c}\exp\left(\frac{s_{j,uv}^{\mathrm{co}}-1}{0.1}\right).
\end{aligned}
$$

$$
P_c(v\mid u)=\tfrac12\frac{A_{c,uv}}{\sum_{w\in C_t(u)}A_{c,uw}}+\tfrac12\frac{B_{c,uv}}{\sum_{w\in C_t(u)}B_{c,uw}}
$$

随后逐行除以行最大值量化为 `256×112` uint8（报文类型 `kind=3`）下发给学生 $`c`$，学生解码并再次行归一化为 $`\widehat P_c`$。

2. **固定 256 边线性平均共簇目标（包含全部 6 端）**：聚合者直接在已收到的 6 份 $`\widehat q_j`$ 上计算固定边内积并求均值，量化为 256 字节 uint8 向量（报文类型 `kind=10`，每端每轮 ≤272 B）下发：

$$
b_{uv}^{\mathrm{edge}}=\operatorname{round}\left(255\cdot\tfrac16\sum_{j=0}^{5}\widehat q_{j,u}^{\top}\widehat q_{j,v}\right),\qquad \bar r_{uv}=\frac{b_{uv}^{\mathrm{edge}}}{255}
$$

聚合者自身也使用同一量化值 $`b_{uv}^{\mathrm{edge}}/255`$，确保切换聚合节点时所有客户端收到逐 bit 一致的数值目标。所有 uint8 与 uint16 报文均经 16 B 报文头封装，逐包选择 DEFLATE 压缩与原始字节中较短者传输（无损还原量化值）。

## 4. 共用五视图公共近邻图与票分

每端融合原图与上、下、左、右一像素零填充平移视图的编码特征：

$$
\bar z_{c,u}=\operatorname{Normalize}\left(0.5\,z_c(x_u)+0.125\sum_{a\in\{\mathrm{up},\mathrm{down},\mathrm{left},\mathrm{right}\}}z_c(T_a(x_u))\right)
$$

在全 512 张公共图上按 $`\bar z_{c,u}^{\top}\bar z_{c,v}`$ 降序取 Top-8 邻居 $`G_c(u,r)`$（排除自身，稳定排序），定义单端票分（自边置禁选哨兵）：

$$
V_c(u,v)=\sum_{r=1}^{8}(9-r)\left[2\,\mathbf{1}_{\{G_c(u,r)=v\}}+\mathbf{1}_{\{G_c(v,r)=u\}}\right]
$$

## 5. 两档方案的唯一差异：跨端重排 vs 本端排序

### 差异 A：`anchored_stateless`（跨端近邻重排档）

五个非聚合端额外上传 `512×8` 小端 uint16 近邻编号（`kind=8`，≤8,208 B/端）。聚合者为学生 $`c`$ 取本端前三提案 $`\Pi_c(u)=\operatorname{Top3}_v V_c(u,v)`$，构建综合票分：

$$
S_c(u,v)=V_c(u,v)+\tfrac15\sum_{j\ne c}V_j(u,v)
$$

$$
p_c(u)=\arg\max_{v\in\Pi_c(u)}S_c(u,v),\qquad n_c(u)=\arg\min_{v\in C_t(u),\,v\ne p_c(u)}S_c(u,v)
$$

并将 `256×2` uint16 正负例编号（`kind=9`，≤1,040 B/端）下发给学生 $`c`$。

### 差异 B：`pairgraph_local_stateless`（本端排序档）

不上传近邻图、不下发正负例编号（`kind=8, 9` 均为 0 字节），每端仅按本端票分选择：

$$
p_c(u)=\arg\max_{v\ne u}V_c(u,v),\qquad n_c(u)=\arg\min_{v\in C_t(u),\,v\ne p_c(u)}V_c(u,v)
$$

注意：本端排序档仍完整参与第 3 节的跨端双通道 ESD 教师与固定边目标交换，**不是纯本地训练**。

## 6. 共用公开蒸馏更新（4 步 Adam + EMA 键编码器）

每轮将 256 个查询均分为 4 批（每批 64）；固定 256 条边中抽样 128 条分为 2 批（每批 64），在 4 步中循环复用 2 遍。每步先以动量 0.99 更新 EMA 键编码器（在在线优化器 step 之前）：

$$
\widetilde{\theta}_c\leftarrow 0.99\,\widetilde{\theta}_c+0.01\,\theta_c
$$

以在线编码器计算查询与固定边特征 $`z`$，以无梯度的 EMA 键编码器计算候选与排序正负例特征 $`\widetilde z`$，使用独立优化器 `Adam(encoder, lr = 1e-3)` 最小化：

$$
L_c^{\mathrm{pub}}=L_c^{\mathrm{edge}}+L_c^{\mathrm{KD}}+L_c^{\mathrm{rank}}
$$

$$
L_c^{\mathrm{edge}}=\operatorname{mean}_{(u,v)\in B_E}\left[\bar r_{uv}(1-z_u^{\top}z_v)+(1-\bar r_{uv})[z_u^{\top}z_v-0.5]_+^2\right]
$$

$$
L_c^{\mathrm{KD}}=\frac{1}{\lvert B_Q\rvert}\sum_{u\in B_Q}\operatorname{KL}\left(\widehat P_c(\cdot\mid u)\,\middle\|\,\operatorname{softmax}_v(z_u^{\top}\widetilde z_v/0.1)\right)
$$

$$
L_c^{\mathrm{rank}}=0.25\,\operatorname{mean}_{u\in B_Q}\left[0.10+z_u^{\top}\widetilde z_{n_c(u)}-z_u^{\top}\widetilde z_{p_c(u)}\right]_+
$$

## 7. 无状态临时聚合节点轮换与通信上界

每 $`T=10`$ 轮按确定性轮询切换聚合节点：

$$
a_t=\left\lfloor\frac{t-1}{T}\right\rfloor\bmod 6
$$

300 轮中 6 个客户端各承担 50 轮聚合，共 29 次切主。由于彻底移除了有状态的 `ScoreProtocol` 差分编码，**切主时不需要任何状态迁移、建链或图重注册**（0 迁移字节），仅计入切主通知与 8 B 固定回执 ACK（29 次共 11,990 B）。离线单测已验证全 6 节点轮换与固定端 0 在末轮编码器权重上逐 bit 一致。

每轮、每个非聚合端的严格报文上界（含 16 B 报文头）：

| 方向 | 报文 | 上界字节 | 适用档位 |
| --- | --- | ---: | --- |
| 上行 | `256×112` uint8 余弦矩阵（`kind=1`） | 28,688 | 共用 |
| 上行 | `512×10` uint8 软归属矩阵（`kind=2`） | 5,136 | 共用 |
| 下行 | `256×112` uint8 双通道教师（`kind=3`） | 28,688 | 共用 |
| 下行 | `1×256` uint8 固定边聚合目标（`kind=10`） | 272 | 共用 |
| 上行 | `512×8` uint16 近邻编号（`kind=8`） | 8,208 | 仅 `anchored_stateless` |
| 下行 | `256×2` uint16 正负例编号（`kind=9`） | 1,040 | 仅 `anchored_stateless` |

五个非聚合端在 300 轮、29 次切主（每次保守预留 1,024 B 控制开销）下的严格数学上界：

$$
U_{\mathrm{local}}=300\times5\times62{,}784+29\times1{,}024=94{,}205{,}696\ \mathrm{B}<120{,}000{,}000\ \mathrm{B}
$$

$$
U_{\mathrm{anchored}}=300\times5\times72{,}032+29\times1{,}024=108{,}077{,}696\ \mathrm{B}<120{,}000{,}000\ \mathrm{B}
$$

网络总字节 $`B`$ 每包计一次；节点侧收发负担 $`N_c=\mathrm{Tx}_c+\mathrm{Rx}_c`$ 满足 $`\sum_c N_c=2B`$；单端累计峰值与单轮突发峰值定义为：

$$
P_{\mathrm{cum}}=\max_c\sum_t(\mathrm{Tx}_{c,t}+\mathrm{Rx}_{c,t}),\qquad P_{\mathrm{round}}=\max_{c,t}(\mathrm{Tx}_{c,t}+\mathrm{Rx}_{c,t})
$$

评估仍为各端在当前私有特征上拟合 KMeans（`n_init=3, max_iter=100, random_state=seed+101*c`），预测 2,000 张测试图并计算 Hungarian ACC、NMI、ARI 与最差端 ACC。

[主页结果](../README.md) · [单 8-bit 300 轮归档](../outputs/mnist_stateless_8bit/results_full/) · [基线机制与口径分析](BASELINE_ANALYSIS.md) · [旧 4-bit+8-bit 轮换方法](HISTORICAL_ROTATING_4BIT_METHOD.md)

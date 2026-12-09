# 自适应公共共识锚定协议（Adaptive Consensus v2）

`consensus_anchor_adaptive_v2_nearest` 是本仓库的**已知簇数（固定 $K$）参照方法**（仓库当前默认主方法已升级为无需先验 $K$ 的 [Adaptive-K 协议](UNKNOWN_K_BASELINE.md)）。它在无状态单 8-bit 轮换关系蒸馏（`anchored_stateless`）的基础上，零新增上行字节地复用各端每轮本来就要上传的公共 `PairGraph`（`512×8` 邻居索引），在每 5 轮一次的中心重设阶段完成**“协调器侧去噪共识划分 + 客户端侧覆盖率自校准锚定”**，并在训练端引入**稳健公开蒸馏学习率（`--public-distill-lr 1e-4`）**与**零新增通信的公共池本地重建锚定（`--public-ae-anchor`）**。默认锚定权重为 **0.25**，覆盖率全变差阈值为 **0.25**（分别由 `--anchor-weight` 与 `--coverage-threshold` 控制）。

当前 v2 直接采用普通 KMeans 的最近中心公共划分，簇容量由样本的谱嵌入决定，并以**解耦评估口径**（`repr_test`、`priv_pub_kmeans`、`delivered_proto`、`global_private_consensus`）衡量表征与端到端聚类交付。此前的等容分配版 `consensus_anchor_adaptive_v2` 作为历史对照保留。 [最新新口径三场景配对结果](../outputs/mnist_v2_decoupled_lr1e4/results_300/README.md)

---

## 一、核心设计动机：为什么需要自适应共识 v2？

1. **原 `anchored_stateless` 的痛点（Non-IID 语义错位）**：原方法每 5 轮仅在各端私有特征上独立运行 KMeans。强 Non-IID 下不同客户端拥有的类别截然不同（部分小端仅含 1–3 个主导类），导致不同客户端第 $`k`$ 个簇槽位代表的数字类别完全错位，重设中心后共簇关系蒸馏信号迅速模糊。
2. **简单固定共识（`consensus_anchor_knn`）的双刃剑**：若强迫全体客户端一律按公共共识初始化中心，虽然缓解了 Non-IID 错位，却会产生两个副作用：
   - **IID 回音室锁死**：即使将公共锚定权重降到 `0.25`，类别本来均衡的 IID 客户端仍会被持续锁入同一份早期粗糙划分（`cross_client_slot_agree ≈ 0.95`），放弃独立特征探索，历史等容 v2 主表中 IID 300 轮均分从 `50.72%` 跌至 `48.47%`。
   - **少数偏斜端污染共识图**：在强 Non-IID 下，样本极度集中于单个数字的小客户端（如 `1503 c3` 含 97% 数字 1、`N=250`）在训练中期容易发生大簇塌缩，其公共近邻质量明显下降；若与正常端等权相加并保留单端 hub 噪声边，全局共识划分质量（`consensus_pub_ari`）会随训练退化，反过来拖垮自身与同伴。

因此，Adaptive Consensus v2 的两条设计原则是：
- **先让共识本身干净**：压低退化端权重、过滤虚假近邻 hub 边、对谱嵌入做行归一化；
- **只锚定真正缺类的端**：局部覆盖均衡的端自动零损伤回退私有 KMeans。

---

## 二、协议步骤（每 5 轮中心重设，$`t \equiv 1 \pmod 5`$）

### 1. 协调器侧：LOO 一致性加权互近邻共识与 NJW 平衡谱划分

协调器首先收集全部 6 个客户端在五视图平移增强特征（`0.5 × 原图 + 4 × 0.125 一像素平移` 后 L2 归一化）上的公共 Top-8 邻居索引 $`G_c \in \{0,\dots,511\}^{512\times 8}`$（非聚合端直接复用本来就需要发送的 `kind=8` 报文，**0 新增上行字节**）。

设第 $`r \in \{1,\dots,8\}`$ 名近邻的排序票分为 $`\rho_r = 9 - r`$，协调器对每个客户端 $`c`$ 构造三份 $`512 \times 512`$ 矩阵（对角线均置 0）：

- **对称近邻投票阵** $`M_c^{\mathrm{sym}} = \frac{1}{2}(A_c + A_c^{\top})`$，其中 $`A_c(u, v) = \sum_{r=1}^8 \rho_r\bigl[2\mathbf{1}\{G_c(u,r)=v\} + \mathbf{1}\{G_c(v,r)=u\}\bigr]`$；
- **双向互近邻阵** $`M_c^{\mathrm{mut}}(u,v) = \min\bigl(R_c(u,v),\, R_c(v,u)\bigr)`$，其中 $`R_c(u,v) = \sum_{r=1}^8 \rho_r \mathbf{1}\{G_c(u,r)=v\}`$，只保留互为 Top-8 的双向可靠近邻，抑制塌缩端的高入度 hub 伪连接；
- **无向边支持指示阵** $`B_c(u,v) = \mathbf{1}\{v \in G_c(u) \lor u \in G_c(v)\}`$。

接着通过**留一跨端余弦一致性（LOO Agreement）**自动分配客户端权重（无标签）：将 $`M_c^{\mathrm{sym}}`$ 展平单位化为 $`\widehat v_c = \mathrm{vec}(M_c^{\mathrm{sym}})/\|\mathrm{vec}(M_c^{\mathrm{sym}})\|_2`$，度量每个客户端与其余 5 端合计拓扑的一致性，取非负余弦的平方作权：

$$
s_c = \max\!\left(0,\; \left\langle \widehat v_c,\; \frac{\sum_{j\neq c}\widehat v_j}{\left\|\sum_{j\neq c}\widehat v_j\right\|_2} \right\rangle\right),\qquad w_c = \frac{s_c^2}{\sum_{j=0}^{5} s_j^2}.
$$

再对对称投票边施加跨端多客户端支持门控（至少获得 2 个客户端共同支持 $`\mathbf{1}[\sum_{j=0}^5 B_j \ge 2]`$），将互近邻与多端支持对称图等比融合并加入 $`10^{-4}`$ 连通桥形成亲和图 $`W^{\mathrm{cons}}`$：

$$
M^{\mathrm{mut}} = \sum_{c=0}^{5} w_c M_c^{\mathrm{mut}},\qquad M^{\mathrm{sym}} = \left(\sum_{c=0}^{5} w_c M_c^{\mathrm{sym}}\right) \odot \mathbf{1}\!\left[\sum_{c=0}^{5} B_c \ge 2\right],
$$

$$
W^{\mathrm{cons}} = \frac{1}{2}\frac{M^{\mathrm{mut}}}{\max(M^{\mathrm{mut}}, 1)} + \frac{1}{2}\frac{M^{\mathrm{sym}}}{\max(M^{\mathrm{sym}}, 1)} + 10^{-4}(\mathbf{1}\mathbf{1}^{\top}-I).
$$

在 $`W^{\mathrm{cons}}`$ 上提取前 10 维归一化图拉普拉斯谱嵌入 $`U \in \mathbb{R}^{512\times 10}`$（保留第一分量），应用 **Ng-Jordan-Weiss（NJW）行归一化** $`\tilde u_i = u_i / \max(\|u_i\|_2, 10^{-12})`$，然后执行普通 KMeans，按与最近谱中心的平方欧氏距离分配公共样本，得到全局对齐的公共共识伪标签 $`y^{\mathrm{pub}} \in \{0,\dots,9\}^{512}`$，并通过 `kind=11`（`uint8[512]`）广播给 5 个非聚合端。

### 2. 客户端侧：基于覆盖率全变差的自适应选中心与异构 EM

各端特征维度互相独立（128 维或 256 维），只在公共样品编号 $`u \in \{0,\dots,511\}`$ 上共享语义对齐的标签 $`y_u^{\mathrm{pub}}`$。客户端 $`c`$ 计算各公共簇在自己当前特征空间中的原型质心：

$$
\mu_{c,k}^{\mathrm{pub}} = \frac{1}{|\{u: y_u^{\mathrm{pub}}=k\}|}\sum_{u:\, y_u^{\mathrm{pub}}=k} z_c(x_u^{\mathrm{pub}}),\qquad k=0,\dots,9.
$$

随后分别将本端私有样本 $`X_c^{\mathrm{priv}}`$ 与公共样本 $`X^{\mathrm{pub}}`$ 按欧氏距离分配到这组公共原型，统计归一化 10 维占用频率 $`p_c^{\mathrm{priv}}, p_c^{\mathrm{pub}}`$，计算全变差距离 $`d_c`$（日志记录为 `coverage_tv`）：

$$
d_c = \frac{1}{2}\sum_{k=0}^{9}\left|p_{c,k}^{\mathrm{priv}} - p_{c,k}^{\mathrm{pub}}\right| \in [0, 1].
$$

| 本地判定条件 | 中心与温度拟合方式 | 物理含义与效果 |
| --- | --- | --- |
| $`d_c < 0.25`$ | **回退原私有 KMeans**（`fit_private_clusters`） | 本地私有数据已覆盖大多数类别结构（如 IID 全部客户端与均衡 Non-IID 端），保留自由独立探索，彻底避开回音室锁定。 |
| $`d_c \ge 0.25`$ | **公共锚定 EM**（5 轮交替迭代，$`w=0.25`$） | 局部严重缺类，用公共原型锚住本地缺失类的簇中心并对齐跨端簇语义；公共样品归属固定，私有样本随迭代细化簇中心。 |

公共锚定 EM 每步更新式与温度估计为：

$$
\mu_{c,k} \leftarrow \frac{\sum_{x\in C_{c,k}^{\mathrm{priv}}} z_c(x) + 0.25 \sum_{u:\, y_u^{\mathrm{pub}}=k} z_c(x_u^{\mathrm{pub}})}{|C_{c,k}^{\mathrm{priv}}| + 0.25\,|\{u:\, y_u^{\mathrm{pub}}=k\}|},\qquad
\tau_c = \max\!\left(\frac{\mathrm{median}_{z\in Z_c^{\mathrm{priv}}\cup Z_c^{\mathrm{pub}}}\bigl[d_2(z)-d_1(z)\bigr]}{\log 4},\; 10^{-8}\right).
$$

### 3. 本地公共池重建锚定与稳健公开蒸馏（零新增通信）

在强 Non-IID 下，单纯用 `lr=1e-3` 的双通道关系 KL 持续蒸馏 300 轮会导致粗糙共簇教师（`public_ari ≈ 0.3`）将 128/256 维编码器过度量化塌缩（特征有效秩从 ~30 跌至 ~17，测试集表征聚类 ACC 甚至低于未协作的 `Local_AE`）。主方法在零新增通信下做两项稳健化修正：

1. **零通信公共池本地重建锚定（`--public-ae-anchor`，默认开启）**：每轮完成私有数据 MSE 重建后，利用各端本地已持有的 512 张无标签公共图额外执行 1 个 epoch 的 AE 重建，为严重缺类的偏斜小端提供全类别几何保真锚点。
2. **稳健公开蒸馏步长（`--public-distill-lr 1e-4`，默认）**：将公开关系蒸馏的 Adam 学习率从 `1e-3` 降至 `1e-4`，使编码器在保留高有效秩（`erank ≈ 28–31`）的前提下稳定吸收跨端语义关系。

---

## 三、解耦评估口径与通信上界

为避免单端纯私有拟合 `fit(private[c]) -> predict(test)` 在 `dirichlet_0.1` 下因缺类产生的 55%–64% 硬上限，主入口同时输出四项解耦指标（并保留旧 `legacy_private` 列作历史兼容）：

- **`repr_test`**：冻结各端编码器在完整 10 类测试集（2,000 张）上做 `KMeans(K=10, n_init=20)` 评估纯表征聚类质量；
- **`priv_pub_kmeans`**：在客户端本地可见的 `private[c] ∪ public` 上拟合 `KMeans(K=10, n_init=20)` 预测 `test`（零测试集泄露）；
- **`delivered_proto`**：直接用各端实时交付原型 `fits[i]` 预测 `test`（零测试集泄露）；
- **`global_private_consensus`**：各端用公共共识锚定原型对全部 3,000 私有样本打标并全局做单次 Hungarian 匹配。

| 项目 | 数值与说明 |
| --- | --- |
| 新增上行通信 | **0 B**（复用原 `PairGraph` 的 `kind=8` 近邻索引上报；公共池重建锚定纯本地执行） |
| 新增下行通信 | 每次全局刷新（每 5 轮，共 60 次）向 5 个非聚合端发送 `kind=11`（`uint8[512]` + 16 B 头 ≤ 528 B/端/次），300 轮理论总上界 158,400 B，实际总下行取决于报文压缩后的大小 |
| 300 轮严格数学上界 | $`108{,}077{,}696 + 60 \times 5 \times 528 = 108{,}236{,}096\;\mathrm{B} \approx 108.24\;\mathrm{MB} < 120\;\mathrm{MB}`$ |
| 实际总流量 | 默认主方法（`lr=1e-4` + 公共重建）在 IID、Dirichlet 0.1、Long-tail 分别为 **81.01、79.93、79.23 MB** |

---

## 四、复现入口与实验边界

- 主实现入口：[experiments/public_consensus_kmeans/consensus_study.py](../experiments/public_consensus_kmeans/consensus_study.py)
- 离线单元测试：[experiments/public_consensus_kmeans/test_consensus_study.py](../experiments/public_consensus_kmeans/test_consensus_study.py)
- 最新解耦评估三场景 300 轮归档：[outputs/mnist_v2_decoupled_lr1e4/results_300/README.md](../outputs/mnist_v2_decoupled_lr1e4/results_300/README.md)
- 历史旧口径归档：[旧容量对照](../outputs/mnist_v2_public_capacity/results_300/README.md) · [旧等容 v2 四种子归档](../outputs/mnist_adaptive_consensus_v2/results_full/) · [旧 v1 归档](../outputs/mnist_adaptive_knn/)

```powershell
# 离线单测与合成冒烟（无需下载 MNIST）
python -B -m pytest experiments/public_consensus_kmeans/test_consensus_study.py -q --import-mode=importlib

# 运行 300 轮、三场景、两个种子的默认主方法
./Start-AdaptiveConsensus300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> -Output <EMPTY_DIR>
```

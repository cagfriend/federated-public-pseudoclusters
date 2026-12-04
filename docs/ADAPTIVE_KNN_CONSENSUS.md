# 自适应 KNN 公共共识

`consensus_anchor_adaptive` 是仓库当前主方法。它在原 `anchored_stateless` 的 8-bit 轮换关系蒸馏上增加公共共识中心。每到第 1、6、11 轮等中心刷新轮，协调者产生一套公共簇划分，每个客户端在自己的特征空间中决定采用公共锚定中心还是私有 KMeans 中心。默认公共样本权重为 **0.25**，选择阈值为 **0.25**，分别由 `--anchor-weight` 和 `--coverage-threshold` 设置。

## KNN 怎样形成公共共识

1. 各端对同一顺序的 512 张公共图编码。每张图使用原图和上、下、左、右各平移一像素的零填充视图，按 `0.5 + 4 × 0.125` 融合后作 L2 归一化。按特征余弦找每张图的前 8 个邻居，排除自身并稳定排序。
2. 原排名蒸馏已经需要每端的 `512×8` 邻居索引。KNN 共识复用这份 `kind=8` 报文。令第 $r$ 名的权重为 $9-r$，每个 $u\to v$ 候选给 $R_{uv}$ 加 $2(9-r)$、给 $R_{vu}$ 加 $9-r$。协调者累加六端的票，包含自己的图。
3. 令 $S=(R+R^\top)/2$，对非对角元素使用 $S_{uv}/\max(1,\max S)+10^{-4}$，对角设为 0。小常数使图连通。用归一化图拉普拉斯的谱嵌入取 10 维，保留第一个谱分量。先在谱坐标上做 KMeans，再交替执行匈牙利分配和更新中心，最多 5 次。匈牙利分配的槽位数固定为每簇 51 或 52 张。
4. 协调者把 512 个公共簇编号作为 `uint8` 的 `kind=11` 报文分别发给其余五端。各端据公共样本 ID 对应同一批图。邻居编号和簇编号可以跨端传输，每端的特征维度可以不同。

已有 `PairGraphTeacher.observe` 和 `votes` 实现邻居提取与投票。新入口中的 `knn_consensus_graph`、`balanced_spectral` 和 `balanced_partition` 实现建图及公共划分。代码可同时运行固定 KNN 和稠密余弦共识对照。[实验入口](../experiments/public_consensus_kmeans/consensus_study.py) · [原近邻图教师](../experiments/relation_research/pair_graph_teacher.py)

## 客户端怎样选中心

设 $y_u$ 是公共图 $u$ 的共识编号，$z_c$ 是客户端 $c$ 当前的归一化编码。先对每个公共簇计算本端的原型 $\mu^\mathrm{pub}_{c,k}$，即该簇内公共图本端表示的均值。再把本端私有图和公共图分别分配给同一组最近原型，得到归一化的十维频率 $p_c^\mathrm{priv}$、$p_c^\mathrm{pub}$。计算总变差距离

$$
d_c=\tfrac12\sum_{k=1}^{10}\left|p^\mathrm{priv}_{c,k}-p^\mathrm{pub}_{c,k}\right|.
$$

| 本端条件 | 采用的中心和温度 |
| --- | --- |
| $d_c<0.25$ | 原私有 KMeans。从本端私有表示拟合 10 个中心，用私有距离间隔估计温度。 |
| $d_c\ge0.25$ | 公共锚定 EM。以公共簇原型初始化，私有图按最近中心重分配、公共图的共识归属固定，最多更新 5 次。用私有和公共样本的距离间隔估计温度。 |

共识分支每步中心更新为

$$
\mu_{c,k}\leftarrow
\frac{\sum_{x\in C^\mathrm{priv}_{c,k}}z_c(x)+w\sum_{u:y_u=k}z_c(x_u)}
{|C^\mathrm{priv}_{c,k}|+w\,|\{u:y_u=k\}|},\qquad w=0.25.
$$

每端用选中的中心和温度生成一套公共软隶属度，再走原有固定边、双通道 KD 和近邻排序三项公共损失。中心与温度在下一次刷新前复用。门控只读取当前表示、公共共识划分与各端自己的输入样本。实验中的 MNIST 标签用于划分、评估和事后诊断。

## 为什么这样做

**重排簇标签等价于对隶属度矩阵换列。** 如果每端沿用相同的分组与隶属度，换列对本端的共簇矩阵 $Q_cQ_c^\top$ 没有影响。KNN 共识用公共图重新构造中心，从而改变软隶属度和真实进入蒸馏的样本对关系。[簇编号置换检查](../outputs/mnist_adaptive_knn/results_50/mnist_permutation.csv)

强 Non-IID 下，私有样本可能集中在少数类别，纯私有 KMeans 会用多个中心描述同一类。公共锚点可以补充本端覆盖较少的结构。IID 下，各端常有足够的私有样本，固定公共归属和等容量分簇可能把错误的公共关系反复写入中心。用同一组公共原型测两组占比，可以按端、按刷新轮衡量覆盖差异。公共簇的等容量是对谱划分的约束，门控使用的是两组样本在本端重新做最近原型分配后的频率。

门控是保守的经验规则。较大的 TV 可以来自类别覆盖差异，也可以来自当前表示与公共原型的几何失配。阈值 0.25 是短程实验预先固定的设置，跨数据集的适用性仍待验证。公共分簇是无监督伪标签，槽位一致率不能代替真实同类边质量或测试 ACC。

## 通信

| 项目 | 默认设置 |
| --- | --- |
| 新增上行 | 0 B。复用 `kind=8`，每轮只上传所选中心产生的同一份软隶属度矩阵。 |
| 新增下行 | 每次共识刷新 5 份 `kind=11`，每份 512 B 数据和 16 B 报头，最多 2,640 B。 |
| 实际新增下行 | 四颗种子的均值约为 50 轮 14 KB、300 轮 84 KB。整个协议的实测总字节见归档。 |
| 300 轮通信上界 | $108{,}077{,}696 + 60\times5\times528=108{,}236{,}096$ B，约 108.24 MB。 |

上界采用六端、公共池 512 张、每 10 轮切换聚合者、每 5 轮更新共识的设置。报文在原始编码与 DEFLATE 中取更短的一种。上界包含切换控制预算，未含传输层开销。50 轮与 300 轮均有实测归档。上表的 108.24 MB 是 300 轮报文上界。

## 复现

在仓库根目录运行，MNIST 目录下应有 `MNIST/raw`。主方法是该入口的默认选择。指定独立输出目录可以同时对照多项设置。

~~~powershell
python -B -m experiments.public_consensus_kmeans.test_consensus_study
python -B -m experiments.public_consensus_kmeans.consensus_study --rounds 50 --seeds 1501,1502,1503,1504 --data-dir ./data --output results/adaptive_knn_50
python -B -m experiments.public_consensus_kmeans.consensus_study --rounds 50 --seeds 1501,1502,1503,1504 --data-dir ./data --methods anchored_stateless,consensus_anchor_knn,consensus_anchor_adaptive --anchor-weight 0.25 --coverage-threshold 0.25 --output results/adaptive_knn_comparison_50
~~~

300 轮四种子配对的复现命令如下，两种方法使用相同的锚点权重。

~~~powershell
python -B -m experiments.public_consensus_kmeans.consensus_study --rounds 300 --seeds 1501,1502,1503,1504 --data-dir ./data --methods consensus_anchor_adaptive,consensus_anchor_knn --anchor-weight 0.25 --coverage-threshold 0.25 --output results/adaptive_knn_comparison_300
~~~

输出包括逐端测试 ACC、NMI、ARI，训练曲线，门控距离及选择记录，每轮通讯账本和源文件摘要。[300 轮配对实验](../outputs/mnist_adaptive_knn/results_300/README.md) · [50 轮配对实验与局限](../outputs/mnist_adaptive_knn/results_50/README.md) · [原单 8-bit 方法](METHOD.md) · [历史研究](RESEARCH_HISTORY.md)

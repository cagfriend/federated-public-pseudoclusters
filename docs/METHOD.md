# 轮换聚合关系蒸馏：共用实现与两种排序方案

当前统一入口：[rotating_comparison.py](../experiments/relation_research/rotating_comparison.py)。训练循环为独立副本 [rotating_trainer.py](../experiments/relation_research/rotating_trainer.py)，不会覆盖历史 [qflesd_ablation.py](../experiments/relation_research/qflesd_ablation.py)。通信见 [rotating_transport.py](../experiments/relation_research/rotating_transport.py)，近邻投票见 [pair_graph_teacher.py](../experiments/relation_research/pair_graph_teacher.py)。

## 1. 目标、场景和标记

目标是在可接受精度折中下减少多端数据/容量异构、同族不同宽度模型的传输字节及单端通信负担。不是追求所有划分、种子、指标同时最优。

六客户端 $`c\in\{0,\ldots,5\}`$；宽度 $`(128,128,128,256,256,256)`$；私有样本数 $`(250,500,750,250,500,750)`$；共享有序公共库 $`X^{pub}`$ 含512张图，测试2000张图；聚类数 $`K=10`$。MNIST灰度输入展平至784维并除以255。正式比较为种子1501、1502，各自IID和容量约束Dirichlet $`\alpha=0.1`$，各方法均300轮。

训练损失、教师与近邻选择不使用真实类别；类别用于实验数据划分和最终评价。所有客户端模型独立，未传输或平均本方法的模型权重；公共图预置且ID顺序统一。异构宽度通过公共样本关系对齐，而非坐标或簇编号对齐。

## 2. 共用初始化和私有训练

每端在线编码器、线性解码器、原生头分别定义为

```math
h_c(x)=\mathrm{ReLU}(W_cx+b_c),\qquad z_c(x)=\frac{h_c(x)}{\max(\|h_c(x)\|_2,10^{-12})},
```

```math
\widehat x_c=\sigma(D_ch_c+d_c),\qquad \ell_c=H_c\mathrm{sg}(z_c)+b_c^{head}.
```

无自编码器预训练。初始私有特征KMeans给出固定伪标签 $`y_c^0`$；独立线性头学习这些标签，头部输入停止梯度。EMA键编码器 $`\widetilde f_c`$ 初始化为在线编码器副本，只包含编码器参数。

每轮先按batch=64遍历一轮私有样本，优化

```math
L_c^{priv}=\mathrm{MSE}(\widehat x_c,x)+\mathrm{CE}(\ell_c,y_c^0).
```

重建使用Adam（编码器+解码器，学习率 $`10^{-3}`$）；原生头使用SGD（学习率0.1）。因此私有头CE不更新编码器；原生头也不参与下面的公开排序损失。

## 3. 共用4-bit固定边通道

预置固定256条公共匹配边 $`E`$。每5轮（第1、6、11……轮）在当前私有特征上重拟合KMeans中心，其他轮复用中心与温度，但每轮重算公共特征和软归属。

设私有特征到最近与次近中心的平方距离为 $`d_1(x),d_2(x)`$，软归属温度为

```math
\tau_c=\max\left(\frac{\mathrm{median}_{x\in X_c^{priv}}[d_2(x)-d_1(x)]}{\log4},10^{-8}\right),
```

```math
q_{c,u,k}=\frac{\exp(-\|z_{c,u}-\mu_{c,k}\|^2/\tau_c)}{\sum_{l=1}^{10}\exp(-\|z_{c,u}-\mu_{c,l}\|^2/\tau_c)}.
```

端内共簇分数 $`r_{c,uv}=\sum_kq_{c,u,k}q_{c,v,k}`$，量化为 $`b_{c,uv}=\mathrm{round}(15r_{c,uv})`$。聚合者将六端（包括学生自身）的整数码求和，下发目标

```math
\bar r_{uv}=\frac{\sum_{c=0}^5 b_{c,uv}}{6\cdot15}.
```

使用原ScoreProtocol的全量/差分编码、确认与提交检查；不是只计理论4-bit载荷。换主时新会话重新注册图、元数据及全量基准，相关报文全部计入。

## 4. 共用稠密双教师

每轮按共享种子 $`[seed,4823,t]`$ 将公共库切成256查询和另一半候选池，每查询配112个轮换候选 $`C_t(u)`$，共28672条关系。所有端生成uint8余弦矩阵（256×112）和软归属矩阵（512×10）：

```math
b_{c,uv}^{cos}=\mathrm{round}[127.5(\mathrm{clip}(z_{c,u}^{\top}z_{c,v},-1,1)+1)],
```

```math
b_{c,u,k}^{q}=\mathrm{round}(255q_{c,u,k}).
```

解码 $`s_{c,uv}^{cos}=b^{cos}_{c,uv}/127.5-1`$，软归属逐行重归一化为 $`\widehat q_c`$（总码为0时回退均匀分布），恢复 $`s^{co}_{c,uv}=\widehat q_{c,u}^{\top}\widehat q_{c,v}`$。取 $`\tau=0.1`$，为学生 $`c`$ 排除自身，用其余五端：

```math
\begin{aligned}
A_{c,uv} &= \frac15\sum_{j\ne c}\exp[(s^{cos}_{j,uv}-1)/\tau], \\
B_{c,uv} &= \frac15\sum_{j\ne c}\exp[(s^{co}_{j,uv}-1)/\tau],
\end{aligned}
```

```math
P_c(v\mid u)=\frac12\frac{A_{c,uv}}{\sum_{w\in C_t(u)}A_{c,uw}}+\frac12\frac{B_{c,uv}}{\sum_{w\in C_t(u)}B_{c,uw}}.
```

顺序是**先指数、再跨端平均、再行归一化，最后两通道等权混合**；不是先分别softmax再平均。固定边包含学生自身，稠密教师排除自身，二者不可混淆。

下发 $`b^P_{c,uv}=\mathrm{round}[255P_c(v\mid u)/\max_wP_c(w\mid u)]`$，学生解码并再行归一化为 $`\widehat P_c`$。这些量化有损；随后DEFLATE仅无损压缩量化后的包，不恢复量化前浮点值。每包比较压缩载荷与原载荷，发较短者；16B头包含类型、轮号、客户端与载荷长度。

## 5. 共用公共近邻图

原图与上/下/左/右一像素零填充平移图特征融合为

```math
\bar z_{c,u}=\mathrm{Normalize}\left(0.5z_c(x_u)+0.125\sum_{a\in\{up,down,left,right\}}z_c(T_a(x_u))\right).
```

在全512图上按 $`\bar z_{c,u}^{\top}\bar z_{c,v}`$ 排序，排除自身，取Top-8有序邻居 $`G_c(u,r)`$；平票使用稳定排序。对 $`u\ne v`$ 的票分

```math
V_c(u,v)=\sum_{r=1}^8(9-r)\left[2\mathbf1\{G_c(u,r)=v\}+\mathbf1\{G_c(v,r)=u\}\right].
```

前向和反向证据不同权；自边设禁选哨兵。票最高候选不一定等于原始余弦Top-1；票分不是真实类别正确率。

## 6. 差异A：Anchored跨端近邻重排

标识：**anchored_rotating**。所有端生成本端图，五个非聚合端上传512×8小端uint16邻居编号。

学生 $`c`$ 的本端候选集为 $`\Pi_c(u)=\mathrm{Top3}_v\,V_c(u,v)`$，综合票分为

```math
S_c(u,v)=V_c(u,v)+\frac15\sum_{j\ne c}V_j(u,v).
```

选择

```math
p_c(u)=\arg\max_{v\in\Pi_c(u)}S_c(u,v),
```

```math
n_c(u)=\arg\min_{v\in C_t(u),\ v\ne p_c(u)}S_c(u,v).
```

即对端只重排本端三个提案，不在整个公共库自由指定正例；负例限于原112候选。正例平票按本端提案顺序，负例平票按原候选顺序。聚合者为五个远端下发256×2正负编号；自身所需目标在本地生成，不计网络。

这是两种方法唯一额外跨端排序知识：其他五端的近邻投票，以及相应的图上行和编号下行。

## 7. 差异B：PairGraph-Local本端排序

标识：**pairgraph_local_rotating**。图计算和票分相同，但不传近邻图、不下发排序编号。每端本地选择

```math
p_c(u)=\arg\max_{v\ne u}V_c(u,v),\qquad n_c(u)=\arg\min_{v\in C_t(u),\ v\ne p_c(u)}V_c(u,v).
```

仍通过第3、4节参与跨端双教师和固定边交换，**不是纯本地训练**。省掉的是额外排序报文，而非所有联邦通信。少票/零票平局仍按候选顺序选取；这并未认证负例一定异类。

## 8. 共用公开更新和总目标

每轮4步Adam（只更新在线编码器，学习率 $`10^{-3}`$）。256查询分4批，每批64；从固定256边中选128条，分两批64边，在4步中重复两遍。四步没有增加独立查询覆盖。

每步先执行键编码器更新（在该步在线优化器step之前）

```math
\widetilde\theta_c\leftarrow0.99\widetilde\theta_c+0.01\theta_c.
```

固定边用在线两端特征，候选、排序正负例用不求梯度的键特征 $`\widetilde z`$：

```math
L_c^{edge}=\mathrm{mean}_{(u,v)\in B_E}\left[\bar r_{uv}(1-z_u^{\top}z_v)+(1-\bar r_{uv})[z_u^{\top}z_v-0.5]_+^2\right],
```

```math
L_c^{KD}=\frac1{|B_Q|}\sum_{u\in B_Q}\,\mathrm{KL}\left(\widehat P_c(\cdot\mid u)\ \middle\|\ \mathrm{softmax}_v(z_u^{\top}\widetilde z_v/0.1)\right),
```

```math
L_c^{rank}=0.25\mathrm{mean}_{u\in B_Q}\left[0.10+z_u^{\top}\widetilde z_{n_c(u)}-z_u^{\top}\widetilde z_{p_c(u)}\right]_+,
```

```math
L_c^{pub}=L_c^{edge}+L_c^{KD}+L_c^{rank}.
```

KL采用batchmean；两种方案的损失系数、优化器、EMA、数据和评估均相同，差异仅在排序样本选择及相关报文。没有全局模型权重、FIFO负例队列或服务端神经网络训练，因此本方案不是FLESD、NNCLR等论文的完整复现。

## 9. 共用临时聚合节点轮换

预先约定周期 $`T=10`$，第 $`t\ge1`$ 轮选

```math
a_t=\left\lfloor\frac{t-1}{T}\right\rfloor\bmod6.
```

端0负责1–10轮，端1负责11–20轮，依此循环；300轮每端承担50轮聚合，共29次切换。客户端模型、私有数据与物理ID不重排；只有协议逻辑角色映射到所选物理节点。浮点教师的成员顺序保持不变。整数协议按映射传输并将下发目标还原到真实客户端ID。

换主计入通知、确认、重新建链/图注册及全量4-bit基准。切主通知与ACK按指定格式计费；不模拟投票选举或延迟旧消息。可靠同步内存序列化、全成员可用，是本次结果的系统边界；不能据此声称真实网络断线容错或选举正确性。

### 轮换Hetero直接baseline

保持原Hetero的本地SimSiam和公共CKA目标，每10轮按同一调度换主。每次把上一轮完整512×512 float32目标核从旧端迁移到新端，保持其一轮滞后目标；序列化后逐字节检查还原。每次约1MiB载荷加头。**本对照选择完整核迁移，不宣称是Hetero迁移压缩最优**；按需核块、压缩或重新计算是不同系统实现，需另外计量其通信和计算。

普通Hetero与FedMKD固定端0，沿用原CompactWire和MLP适配，不人为截断120MB；五方法全部300轮。它们不是原论文ResNet/VGG实验的完整复现。

## 10. 报文字节与保守上界

每个非聚合端每轮，稠密消息最大28,688B余弦上行、5,136B软归属上行、28,688B教师下行，总62,512B。Anchored额外8,208B图上行和1,040B正负编号下行；本端排序这两项为0。全五远端固定边通道每轮上界3,520B，初始建链11,510B。

令 $`R`$ 为轮数，$`J`$ 为除初始外的切换次数。若控制开销每次保守预留1024B，配置绑定的上界为

```math
U_{local}=11510+R(312560+3520)+J(11510+1024),
```

```math
U_{anchored}=11510+R(358800+3520)+J(11510+1024).
```

实际CLI为两方法统一使用更宽的证明（按每轮切换并给本端排序也预留图报文）

```math
U=11510+300(362320+11510+1024)=112467710\mathrm B<120000000\mathrm B.
```

这是上界，不是实际字节，也不是声明实际总流量不随聚合者变化。实际最大Anchored81.98MB、本端排序73.29MB。

## 11. 单端峰值、聚类评估与校验

网络总字节 $`B=\sum_{messages}bytes`$ 每包计一次。端侧收发负担为 $`N_c=Tx_c+Rx_c`$，因此 $`\sum_cN_c=2B`$。

```math
P_{cum}=\max_c\sum_t(Tx_{c,t}+Rx_{c,t}),\qquad P_{round}=\max_{c,t}(Tx_{c,t}+Rx_{c,t}).
```

第一项是长期单节点瓶颈，第二项是瞬时单轮峰值。轮换不必然降低瞬时峰值。表格中的累计峰值为逐轨迹取max后再按两个种子平均；同样不是全端平均。

各端当前私有特征拟合KMeans（n_init=3、max_iter=100、random_state=seed+101c），预测共同测试集，计算Hungarian ACC、NMI、ARI和最差端ACC。原生头单列，不用于改变主评估。主baseline是轮换Hetero、固定Hetero、固定FedMKD；不以Self作本轮主对照。

[五方法300轮归档](../outputs/mnist_rotating_comparison/results_full/)包含20条完整轨迹、逐消息/节点账本、报告和SHA。短程六节点回归验证通过；300轮轮换/固定Hetero所有检查点逐客户端指标一致；历史固定baseline及Anchored的330个匹配检查点ACC/最差端最大差0。仅两个种子，未证明普适性或统计显著性。

[运行设计](ROTATING_COMPARISON.md) · [主页结果](../README.md) · [近期失败研究](RECENT_OPTIMIZATION.md) · [旧固定Anchored方法](HISTORICAL_ANCHORED_METHOD.md)

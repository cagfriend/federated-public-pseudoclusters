# 临时聚合节点下的异构联邦关系蒸馏（MNIST）

研究目标：在**数据/容量异构、同族不同宽度模型**和共享无标签公共库下，以可接受的精度折中减少**应用层总字节与单节点通信负担**。当前发布两个方法档位，均采用每10轮轮询临时聚合节点：

- **Anchored：跨端近邻重排档**。保留ESD双教师，并由其他客户端在本端三个候选内重排正例；IID精度较高，困难种子的弱端保护较好。
- **PairGraph-Local：本端排序档**。保留同样的跨端ESD双教师，只本地产生额外排序正负例；省掉额外近邻编号通信，通信更低。

两者不是“所有场景全面最优”的同一个答案。本端排序不是纯本地训练。本轮主baseline为**同调度轮换Hetero-SSFL、固定Hetero-SSFL和固定FedMKD**，不使用Self作为主baseline。

[详细实现与公式](docs/METHOD.md) · [五方法300轮原始归档](outputs/mnist_rotating_comparison/results_full/) · [近期优化与反证](docs/RECENT_OPTIMIZATION.md) · [历史研究](docs/RESEARCH_HISTORY.md)

## 一、共用实验与每轮实现

场景：6个CPU客户端，编码器宽度[128,128,128,256,256,256]，私有容量[250,500,750,250,500,750]；公共512张MNIST、测试2000张、10簇；种子1501/1502，分别IID和容量约束Dirichlet $`\alpha=0.1`$。灰度图展平为784维并除以255。无AE预训练，标签不参与损失/教师/排序，只用于实验划分及事后评估。

1. **选聚合者**：$`a_t=\lfloor(t-1)/10\rfloor\bmod6`$。第1–10轮端0，第11–20轮端1，依此循环；每端在300轮中聚合50轮，共29次切主。通知、ACK与状态处理计入字节。
2. **私有训练**：线性+ReLU得到 $`h`$，单位化得到 $`z`$；线性解码器加sigmoid重建。每轮batch=64遍历一个私有epoch，重建MSE使用Adam（编码器+解码器，lr = # 临时聚合节点下的异构联邦关系蒸馏（MNIST）

研究目标：在**数据/容量异构、同族不同宽度模型**和共享无标签公共库下，以可接受的精度折中减少**应用层总字节与单节点通信负担**。当前发布两个方法档位，均采用每10轮轮询临时聚合节点：

- **Anchored：跨端近邻重排档**。保留ESD双教师，并由其他客户端在本端三个候选内重排正例；IID精度较高，困难种子的弱端保护较好。
- **PairGraph-Local：本端排序档**。保留同样的跨端ESD双教师，只本地产生额外排序正负例；省掉额外近邻编号通信，通信更低。

两者不是“所有场景全面最优”的同一个答案。本端排序不是纯本地训练。本轮主baseline为**同调度轮换Hetero-SSFL、固定Hetero-SSFL和固定FedMKD**，不使用Self作为主baseline。

[详细实现与公式](docs/METHOD.md) · [五方法300轮原始归档](outputs/mnist_rotating_comparison/results_full/) · [近期优化与反证](docs/RECENT_OPTIMIZATION.md) · [历史研究](docs/RESEARCH_HISTORY.md)

## 一、共用实验与每轮实现

场景：6个CPU客户端，编码器宽度[128,128,128,256,256,256]，私有容量[250,500,750,250,500,750]；公共512张MNIST、测试2000张、10簇；种子1501/1502，分别IID和容量约束Dirichlet $`\alpha=0.1`$。灰度图展平为784维并除以255。无AE预训练，标签不参与损失/教师/排序，只用于实验划分及事后评估。

1. **选聚合者**：$`a_t=\lfloor(t-1)/10\rfloor\bmod6`$。第1–10轮端0，第11–20轮端1，依此循环；每端在300轮中聚合50轮，共29次切主。通知、ACK与状态处理计入字节。
2. **私有训练**：线性+ReLU得到 $`h`$，单位化得到 $`z`$；线性解码器加sigmoid重建。每轮batch=64遍历一个私有epoch，重建MSE使用Adam（编码器+解码器，10^{-3}`$）；原生线性头使用SGD（lr=0.1）学习固定初始KMeans伪标签，其输入detach，不向编码器回传头CE。
3. **固定边交换**：每5轮刷新私有特征KMeans中心和温度，计算公共软归属 $`q_{c,u}`$。固定256匹配边上传 $`\mathrm{round}(15q_{c,u}^{\top}q_{c,v})`$，六端整数求和除以90得到软对比目标 $`\bar r_{uv}`$。含学生自身，使用全量/差分、确认和提交报文；换主重新建链并重建全量基准。
4. **稠密双教师**：每轮256个公共查询，各112个轮换候选，共28672关系；上传uint8余弦256×112和软归属512×10。对学生 $`c`$ 排除自身，先指数再平均，按查询行归一化，最后两通道等权混合：

   ```math
   \begin{aligned}
   P_c(v\mid u) &= \frac12\mathrm{Norm}_v\left[\sum_{j\ne c}e^{(s^{cos}_{j,uv}-1)/0.1}\right] \\
   &\quad + \frac12\mathrm{Norm}_v\left[\sum_{j\ne c}e^{(s^{co}_{j,uv}-1)/0.1}\right].
   \end{aligned}
   ```

   其中 $`s^{co}_{j,uv}=\widehat q_{j,u}^{\top}\widehat q_{j,v}`$，$`\widehat q`$ 是uint8解码后行归一化的软归属。教师逐行除以最大值再量化uint8下发，学生解码并行归一化。量化有损；DEFLATE只无损压缩量化后字节。

5. **构图及排序**：融合原图和四个一像素零填充平移图：$`\bar z=\mathrm{Normalize}(0.5z+0.125\sum_a z(T_a x))`$。每图取Top-8邻居。第 $`r`$ 个邻居贡献前向票 $`2(9-r)`$、反向票 $`9-r`$；自边禁选，平票使用稳定顺序。两种方案的正负例选择见下一节。
6. **公开训练**：256查询拆为四批64；固定256边中采样128边，两批64在四步中重复使用。每步先以0.99更新EMA键编码器，再进行一次Adam（编码器，lr = # 临时聚合节点下的异构联邦关系蒸馏（MNIST）

研究目标：在**数据/容量异构、同族不同宽度模型**和共享无标签公共库下，以可接受的精度折中减少**应用层总字节与单节点通信负担**。当前发布两个方法档位，均采用每10轮轮询临时聚合节点：

- **Anchored：跨端近邻重排档**。保留ESD双教师，并由其他客户端在本端三个候选内重排正例；IID精度较高，困难种子的弱端保护较好。
- **PairGraph-Local：本端排序档**。保留同样的跨端ESD双教师，只本地产生额外排序正负例；省掉额外近邻编号通信，通信更低。

两者不是“所有场景全面最优”的同一个答案。本端排序不是纯本地训练。本轮主baseline为**同调度轮换Hetero-SSFL、固定Hetero-SSFL和固定FedMKD**，不使用Self作为主baseline。

[详细实现与公式](docs/METHOD.md) · [五方法300轮原始归档](outputs/mnist_rotating_comparison/results_full/) · [近期优化与反证](docs/RECENT_OPTIMIZATION.md) · [历史研究](docs/RESEARCH_HISTORY.md)

## 一、共用实验与每轮实现

场景：6个CPU客户端，编码器宽度[128,128,128,256,256,256]，私有容量[250,500,750,250,500,750]；公共512张MNIST、测试2000张、10簇；种子1501/1502，分别IID和容量约束Dirichlet $`\alpha=0.1`$。灰度图展平为784维并除以255。无AE预训练，标签不参与损失/教师/排序，只用于实验划分及事后评估。

1. **选聚合者**：$`a_t=\lfloor(t-1)/10\rfloor\bmod6`$。第1–10轮端0，第11–20轮端1，依此循环；每端在300轮中聚合50轮，共29次切主。通知、ACK与状态处理计入字节。
2. **私有训练**：线性+ReLU得到 $`h`$，单位化得到 $`z`$；线性解码器加sigmoid重建。每轮batch=64遍历一个私有epoch，重建MSE使用Adam（编码器+解码器，lr= $`10^{-3}`$）；原生线性头使用SGD（lr=0.1）学习固定初始KMeans伪标签，其输入detach，不向编码器回传头CE。
3. **固定边交换**：每5轮刷新私有特征KMeans中心和温度，计算公共软归属 $`q_{c,u}`$。固定256匹配边上传 $`\mathrm{round}(15q_{c,u}^{\top}q_{c,v})`$，六端整数求和除以90得到软对比目标 $`\bar r_{uv}`$。含学生自身，使用全量/差分、确认和提交报文；换主重新建链并重建全量基准。
4. **稠密双教师**：每轮256个公共查询，各112个轮换候选，共28672关系；上传uint8余弦256×112和软归属512×10。对学生 $`c`$ 排除自身，先指数再平均，按查询行归一化，最后两通道等权混合：

   ```math
   \begin{aligned}
   P_c(v\mid u) &= \frac12\mathrm{Norm}_v\left[\sum_{j\ne c}e^{(s^{cos}_{j,uv}-1)/0.1}\right] \\
   &\quad + \frac12\mathrm{Norm}_v\left[\sum_{j\ne c}e^{(s^{co}_{j,uv}-1)/0.1}\right].
   \end{aligned}
   ```

   其中 $`s^{co}_{j,uv}=\widehat q_{j,u}^{\top}\widehat q_{j,v}`$，$`\widehat q`$ 是uint8解码后行归一化的软归属。教师逐行除以最大值再量化uint8下发，学生解码并行归一化。量化有损；DEFLATE只无损压缩量化后字节。

5. **构图及排序**：融合原图和四个一像素零填充平移图：$`\bar z=\mathrm{Normalize}(0.5z+0.125\sum_a z(T_a x))`$。每图取Top-8邻居。第 $`r`$ 个邻居贡献前向票 $`2(9-r)`$、反向票 $`9-r`$；自边禁选，平票使用稳定顺序。两种方案的正负例选择见下一节。
6. **公开训练**：256查询拆为四批64；固定256边中采样128边，两批64在四步中重复使用。每步先以0.99更新EMA键编码器，再进行一次Adam（编码器，10^{-3}`$）。候选和排序正负例采用无梯度键特征 $`\widetilde z`$，损失：

   ```math
   L^{pub}=L^{edge}+L^{KD}+L^{rank},
   ```

   ```math
   L^{edge}=\mathrm{mean}_{(u,v)\in B_E}\{\bar r_{uv}(1-z_u^\top z_v)+(1-\bar r_{uv})[z_u^\top z_v-0.5]_+^2\},
   ```

   ```math
   L^{KD}=\mathrm{mean}_{u\in B_Q}\,\mathrm{KL}(\widehat P_c(\cdot\mid u)\|\mathrm{softmax}_v(z_u^\top\widetilde z_v/0.1)),
   ```

   ```math
   L^{rank}=0.25\mathrm{mean}_{u\in B_Q}[0.10+z_u^\top\widetilde z_{n_c(u)}-z_u^\top\widetilde z_{p_c(u)}]_+.
   ```

完整温度、量化、梯度路径和EMA时序见[方法文档](docs/METHOD.md)。本方法不传模型权重、不对齐端内簇编号，也不训练服务端全局神经网络；它不是相关论文的完整复现。

## 二、差异：跨端重排与本端排序

记本端票分 $`V_c(u,v)`$，原112候选集 $`C_t(u)`$，本端最高三票提案 $`\Pi_c(u)`$。

| 项目 | Anchored跨端重排 | PairGraph-Local本端排序 |
|---|---|---|
| 综合票 | $`S_c=V_c+\frac15\sum_{j\ne c}V_j`$ | 只用 $`V_c`$ |
| 正例 | $`p_c=\arg\max_{v\in\Pi_c}S_c(u,v)`$ | $`p_c=\arg\max_{v\ne u}V_c(u,v)`$ |
| 负例 | $`n_c=\arg\min_{v\in C_t(u),v\ne p_c}S_c(u,v)`$ | $`n_c=\arg\min_{v\in C_t(u),v\ne p_c}V_c(u,v)`$ |
| 额外上行 | 五远端各512×8 uint16近邻编号 | 无 |
| 额外下行 | 五远端各256×2 uint16正负例编号 | 无 |
| 共用内容 | 私有训练、双教师、固定边、排序损失、EMA、无损压缩、评估与轮换调度相同 | 同左，仍有跨端教师 |

低票不是“真实异类认证”，最大票也不是“正确类别保证”。区别不通过改变优化器或评估读出来制造收益。

## 三、300轮同场景结果（20条完整轨迹）

每种划分按两个共同种子等权平均。1 MB=1,000,000 B。累计峰值是每条轨迹先取节点最大累计收发，再按种子平均。

### 强Non-IID：Dirichlet $`\alpha=0.1`$

| 方法 | ACC | 平均最差端ACC | 网络总MB | 单端累计峰值MB |
|---|---:|---:|---:|---:|
| Anchored轮换 |34.24%|29.58%|80.71|27.01|
| 本端排序轮换 |34.43%|29.85%|71.44|23.93|
| Hetero轮换 |35.22%|28.20%|178.44|59.78|
| Hetero固定 |35.22%|28.20%|148.01|148.01|
| FedMKD固定 |32.28%|18.65%|2138.78|2138.78|

对直接baseline轮换Hetero：Anchored平均ACC **−0.98pp**、平均最差端 **+1.38pp**、总字节 **−54.77%**、累计峰值 **−54.82%**；本端排序相应为 **−0.78pp、+1.65pp、−59.96%、−59.97%**。

### IID

| 方法 | ACC | 平均最差端ACC | 网络总MB | 单端累计峰值MB |
|---|---:|---:|---:|---:|
| Anchored轮换 |54.58%|53.53%|78.37|26.24|
| 本端排序轮换 |51.45%|50.43%|68.41|22.91|
| Hetero轮换 |45.13%|42.18%|178.44|59.78|
| Hetero固定 |45.13%|42.18%|148.01|148.01|
| FedMKD固定 |48.71%|43.85%|2138.78|2138.78|

对轮换Hetero：Anchored平均ACC **+9.46pp**、总字节 **−56.08%**；本端排序 **+6.33pp、−61.66%**。两种方法平均最差端也更高。

### 逐案例关键取舍（ACC / 最差端）

| 案例 | Anchored轮换 | 本端排序轮换 |
|---|---:|---:|
|1501 IID|58.48% / 57.00%|53.63% / 52.75%|
|1502 IID|50.68% / 50.05%|49.28% / 48.10%|
|1501 Non-IID|35.10% / 29.95%|36.04% / 33.55%|
|1502 Non-IID|33.38% / 29.20%|32.83% / 26.15%|

本端排序更省字节，但IID平均ACC比Anchored低3.13pp；强Non-IID平均ACC略高0.19pp，却在1502最差端低3.05pp。因此保留两个档位，不宣布单一方案全面最优。1502 IID本端排序ACC比FedMKD低0.16pp；Non-IID平均NMI/ARI也不是本端排序全面胜出。[完整表](outputs/mnist_rotating_comparison/results_full/summary.csv)

![五方法300轮曲线与节点负担](outputs/mnist_rotating_comparison/results_full/comparison_curves.png)

## 四、轮换、预算和峰值的实际意义

Hetero轮换保留原SimSiam/CKA目标和一轮滞后教师，迁移完整512×512 float32核。29次核迁移共**30.41MB**，控制开销11,990B；因此总字节148.01→178.44MB（**+20.55%**）。固定与轮换Hetero逐客户端检查点指标一致。

| Hetero指标 | 固定 | 轮换 | 变化 |
|---|---:|---:|---:|
| 单端累计峰值 |148.01MB|59.78MB|−59.61%|
| 单端单轮峰值 |0.820MB|1.541MB|+87.91%|

**长期均衡不等于降低单轮突发**。核迁移是本次指定baseline，不宣称Hetero全核迁移优于核块、压缩或重计算实现。所有方法为可靠同步内存序列化，不是实际网络选举、断线恢复或重传实验。

单节点指标定义：

```math
P_{cum}=\max_c\sum_t(Tx_{c,t}+Rx_{c,t}),\qquad P_{round}=\max_{c,t}(Tx_{c,t}+Rx_{c,t}).
```

网络字节每包计一次；全部节点收发合计为网络总字节两倍。原4-bit差分状态没有免费迁移，换主重新建链和全量回退全部计费。新方法的统一保守300轮上界（每轮都按切换、给本端排序也预留图开销）为

```math
11510+300(362320+11510+1024)=112467710\mathrm B<120000000\mathrm B.
```

实际最大Anchored81.98MB、本端排序73.29MB。强Non-IID轮换Anchored相对旧固定归档总字节仅增加0.28%，匹配精度相同；这是真实观测，不是预设所有数据/调度都零损失。

## 五、近期实验与反证

阅读FedX、NNCLR、FedSC、Hard Negative和Debiased CL的相关方法，保持旧Anchored不变，做单因素短期筛选（1501/1502强Non-IID，≤100轮）：

| 探索 | 实验 | 结果与结论 |
|---|---|---|
| 多视图关系JSD |50轮，系数0.25/1|平均ACC相对Anchored−0.20/−0.65pp，淘汰|
| 互近邻确认 |50轮|平均−0.26pp，跨种子不稳，淘汰|
| 本端单候选正例 |50轮→100轮|50轮+0.66pp，100轮−0.07pp；且比同算法本端负例低0.56pp，淘汰|
| 低教师概率半难负例 |50轮，25%/50%分位|平均−0.73/−1.13pp，两个种子均下降，淘汰|

这些是论文启发的适配消融，不是论文完整复现；低教师概率也不等于已排除假负例。SimSiam预测头原文已阅读，尚未进行对应新训练，不列为完成实验。[详细记录与代码](docs/RECENT_OPTIMIZATION.md) · [短程原始ZIP](outputs/mnist_rotating_comparison/short_studies/)

历史ESD、NormExp、压缩与早期研究继续保留：[历史索引](docs/RESEARCH_HISTORY.md)、[旧固定Anchored方法](docs/HISTORICAL_ANCHORED_METHOD.md)。

## 六、复现与归档校验

环境：Python3.12.7、PyTorch2.7.1、NumPy1.26.4、torchvision0.22.1、scikit-learn1.5.1。完整五方法运行：

~~~powershell
python -B -m experiments.relation_research.rotating_comparison --allow-full --rounds 300 --jobs 4 --rotation-period 10 --seeds 1501,1502 --partitions iid,dirichlet_0.1 --data-dir <MNIST_DATA_ROOT> --output <EMPTY_OUTPUT_DIR>
~~~

归档校验（不启动训练）：

~~~powershell
python -B -m experiments.relation_research.verify_rotating_archive --results outputs/mnist_rotating_comparison/results_full
~~~

绘图复现（不启动训练）：

~~~powershell
python -B -m experiments.relation_research.plot_rotating_comparison --results outputs/mnist_rotating_comparison/results_full
~~~

数据路径是包含MNIST/raw的父目录；首次输出需为空。相同命令加--resume只跳过已完成且通过SHA/配置/数据/代码检查的整条轨迹；不是轮内续训。默认短程≤100轮，300需显式--allow-full。仅强Non-IID可设--partitions dirichlet_0.1。

[五方法实验设计](docs/ROTATING_COMPARISON.md) · [单端逐轮收发CSV](outputs/mnist_rotating_comparison/results_full/node_traffic.csv) · [按划分汇总](outputs/mnist_rotating_comparison/results_full/aggregate_summary.csv) · [原始结果ZIP](outputs/mnist_rotating_comparison/results_full/complete_run.zip)

原始ZIP保存20条逐端轨迹、消息账本和回执。可浏览CSV与原字节一致；先检查archive_checksums，再解压ZIP检查completed.json里的轨迹/报告SHA。当前20/20完成、全部报告校验通过、同案例初始编码器和输入一致；330个历史匹配检查点ACC/最差端差值0。

**证据边界**：每划分仅两个种子；没有预先固定的ACC非劣阈值或统计显著性结论；只支持当前MNIST异宽MLP、可靠同步内存模型下的精度/总字节/节点负担折中，不保证普适性或所有客户端都改善。

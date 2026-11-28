# 近期论文启发优化：代码、结果与反证

当前主发布是[轮换聚合五方法300轮对照](../outputs/mnist_rotating_comparison/results_full/)。本页记录在此之前、以固定端0 Anchored为基础进行的短程探索；不是新的主baseline，也不把短程结果当作300轮结论。

## 阅读依据和适配范围

- [FedX, ECCV 2022](https://arxiv.org/html/2207.09158)：核验多视图关系分布JSD。只借鉴局部一致性，不复现模型平均或全局模型蒸馏。
- [NNCLR, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Dwibedi_With_a_Little_Help_From_My_Friends_Nearest-Neighbor_Contrastive_Learning_ICCV_2021_paper.html)：读取3.2及4.4的支持集硬近邻、InfoNCE、FIFO与Top-k消融。这里只借鉴硬正例选择，本端票Top-1不等于嵌入距离Top-1；互近邻确认是本实验假设，不是NNCLR原论文机制。
- [FedSC, ICML 2024](https://arxiv.org/html/2405.03949v1)：核验局部收缩/排斥与跨端相关矩阵分解。原模型/相关矩阵的坐标假设不直接适配这里异宽独立模型，未实施FedSC复现。
- [Contrastive Learning with Hard Negative Samples, ICLR 2021](https://arxiv.org/html/2010.04592)、[Debiased Contrastive Learning, NeurIPS 2020](https://arxiv.org/html/2007.00224)：核验硬度、假负例和PU去偏先验。这里不假定私有类别先验已知，低教师概率只是代理，不是异类认证。
- [SimSiam, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html)：读取预测头与停止梯度相关段落；尚未训练新预测头，不能列为实验失败方向。

不上传第三方论文PDF/HTML镜像，保留来源链接；论文指标不与本项目MLP指标混为同一场景。

## 实验与结果

保持原Anchored目标、初始化、公开边调度和私有特征KMeans评估，种子1501/1502、强Non-IID。新增代码独立于原方法；未在这轮短程探索自动运行300轮。

| 实验 | 轮数 | 改动 | 对Anchored均值ACC差 | 决定 |
|---|---:|---|---:|---|
| JSD0.25 |50|原图/一像素平移查询对同一EMA候选的关系一致性|−0.20pp|不推进|
| JSD1 |50|同上，权重1|−0.65pp|不推进|
| Mutual |50|原前三正例候选中优先选本端互近邻，空集回退|−0.26pp|不推进|
| Top1 |50|仅保留本端票最高正例，对端仍影响负例|+0.66pp|冻结后复核|
| Top1 |100|相同规则，补充本端负例和Lossless控制|−0.07pp|淘汰；对本端负例又低0.56pp|
| Semi25 |50|教师概率最低25%内取余弦低于正例的最难负例|−0.73pp|两种子均负|
| Semi50 |50|同上，最低50%|−1.13pp|两种子均负|

原Anchored两种子50轮均值34.6042%，100轮35.3583%。JSD0.25在1502上涨0.70pp，但1501下降1.10pp；Top1的50轮正信号没有保持到100轮。Top1本端负例控制仍有跨端ESD，不是0字节self。

这些结果反证的是指定规则/系数与当前场景，不证明多视图、互近邻、硬负例技术本身普遍无效；也不证明co通道或梯度冲突已被确定为根因。筛选只有两个种子，未通过门槛的方案没有继续消耗未使用验证种子。

## 代码和归档

| 研究 | 独立代码 | 原始输出ZIP |
|---|---|---|
| JSD |[consistency_trainer.py](../research/anchored_optimization/consistency_trainer.py)、[run_consistency.py](../research/anchored_optimization/run_consistency.py)|[screen50.zip](../outputs/mnist_rotating_comparison/short_studies/screen50.zip)|
| 近邻候选 |[neighbor_variants.py](../research/anchored_optimization/neighbor_variants.py)、[run_neighbors.py](../research/anchored_optimization/run_neighbors.py)|[neighbors50.zip](../outputs/mnist_rotating_comparison/short_studies/neighbors50.zip)|
| Top1复核 |[confirm_top1.py](../research/anchored_optimization/confirm_top1.py)|[top1_confirm100.zip](../outputs/mnist_rotating_comparison/short_studies/top1_confirm100.zip)|
| 半难负例 |[negative_trainer.py](../research/anchored_optimization/negative_trainer.py)、[run_negatives.py](../research/anchored_optimization/run_negatives.py)|[negative50.zip](../outputs/mnist_rotating_comparison/short_studies/negative50.zip)|

[可浏览末轮结果](../outputs/mnist_rotating_comparison/short_studies/summary.csv) · [全部检查点](../outputs/mnist_rotating_comparison/short_studies/curves.csv) · [ZIP校验](../outputs/mnist_rotating_comparison/short_studies/archive_checksums.json)

两轮接线输出也保存：check2、neighbors2、negative2。原始脚本和输出保持原值，历史脚本含本机数据路径；复现历史脚本需自行调整路径，当前主入口使用--data-dir参数。部分早期探索没有完整运行期源指纹，只在发布时补充代码SHA，不追溯声称更强的运行期保证。

四轮原始记录：[ROUND1](../research/anchored_optimization/ROUND1.md)、[ROUND2](../research/anchored_optimization/ROUND2.md)、[ROUND3](../research/anchored_optimization/ROUND3.md)、[ROUND4](../research/anchored_optimization/ROUND4.md)。

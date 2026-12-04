# 早期优化实现索引

## 阅读依据和适配范围

- [FedX, ECCV 2022](https://arxiv.org/html/2207.09158)：核验多视图关系分布JSD。只借鉴局部一致性，不复现模型平均或全局模型蒸馏。
- [NNCLR, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Dwibedi_With_a_Little_Help_From_My_Friends_Nearest-Neighbor_Contrastive_Learning_ICCV_2021_paper.html)：读取3.2及4.4的支持集硬近邻、InfoNCE、FIFO与Top-k消融。这里只借鉴硬正例选择，本端票Top-1不等于嵌入距离Top-1；互近邻确认是本实验假设，不是NNCLR原论文机制。
- [FedSC, ICML 2024](https://arxiv.org/html/2405.03949v1)：核验局部收缩/排斥与跨端相关矩阵分解。原模型/相关矩阵的坐标假设不直接适配这里异宽独立模型，未实施FedSC复现。
- [Contrastive Learning with Hard Negative Samples, ICLR 2021](https://arxiv.org/html/2010.04592)、[Debiased Contrastive Learning, NeurIPS 2020](https://arxiv.org/html/2007.00224)：核验硬度、假负例和PU去偏先验。这里不假定私有类别先验已知，低教师概率只是代理，不是异类认证。
- [SimSiam, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html)：读取预测头与停止梯度相关段落；尚未训练新预测头，不能列为实验失败方向。

不上传第三方论文PDF/HTML镜像，保留来源链接；论文指标不与本项目MLP指标混为同一场景。

## 代码入口

| 研究 | 独立实现与入口 |
| --- | --- |
| JSD | [consistency_trainer.py](../research/anchored_optimization/consistency_trainer.py) · [run_consistency.py](../research/anchored_optimization/run_consistency.py) |
| 近邻候选 | [neighbor_variants.py](../research/anchored_optimization/neighbor_variants.py) · [run_neighbors.py](../research/anchored_optimization/run_neighbors.py) |
| Top-1 复核 | [confirm_top1.py](../research/anchored_optimization/confirm_top1.py) |
| 半难负例 | [negative_trainer.py](../research/anchored_optimization/negative_trainer.py) · [run_negatives.py](../research/anchored_optimization/run_negatives.py) |

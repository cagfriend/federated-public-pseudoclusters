# 联邦公共伪簇与关系蒸馏实验

当前方法方向是先用其他客户端的关系构建公共伪簇，再用伪簇生成同簇与异簇目标，直接监督本地聚类头。三头配对实验已完成初步验证。第 300 轮跨端伪簇头相对本端伪簇头平均提高约 0.06 个 ACC 百分点，相对原生头平均下降约 0.25 个百分点。[具体训练步骤](docs/METHOD.md) · [实验结果](outputs/mnist_pseudocluster_heads/results_full/heads.csv)

## 方法与场景

MNIST 实验使用 512 张预置公共图、6 个客户端和 128/256 两档编码器宽度，覆盖 IID 和 Dirichlet α=0.1，种子为 1501、1502。各端用私有样本拟合 KMeans 并保留各自模型。实验在单机模拟一个客户端承担聚合角色。

- 原 4-bit 通道在 256 条固定边上传软共簇程度，沿用自适应差分编码。
- 稠密双教师每轮轮换候选图。各端上传 28,672 个量化余弦分数和公共图的量化私有 KMeans 软归属。聚合者对几何关系与软共簇关系等权组合，为每端构建排除自身的教师目标。学生用公共关系损失更新编码器。
- 公共伪簇诊断重放跨端教师轨迹，在第 10、100、250 轮用完整公共亲和图和谱聚类生成 10 个伪簇，比较自身教师与其他五端教师。MNIST 标签只用于事后评价。完整诊断图的通信未计入双教师协议。
- 三头实验每 10 轮刷新伪簇。原生头、本端伪簇头和跨端伪簇头共享一条编码器轨迹，后两者直接学习公共样本对关系。[方法与时序](docs/METHOD.md)

## 已归档证据

| 实验 | 代表结果 |
| --- | --- |
| [量化软教师](outputs/mnist_soft_teacher/results_full/paired.csv) | 比较 1、4、8、16 bit 的教师质量、收益和字节 |
| [锚点蒸馏](outputs/mnist_anchor_bc/results_full/paired.csv) | 第 300 轮跨端锚点相对自身锚点平均 −0.89 个 ACC 百分点 |
| [稠密双教师](outputs/mnist_dense_teacher/results_full/paired.csv) | 第 300 轮跨端相对自身编码器 KMeans ACC 平均 +0.44 个百分点，相对原 4-bit 历史结果平均 −0.75 个百分点。跨端轨迹应用层字节约 94.43–94.47 MB |
| [公共伪簇质量](outputs/mnist_public_cluster_audit/results_full/clusters.csv) | 第 250 轮跨端相对自身平均 ARI 0.207 → 0.270，NMI 0.445 → 0.518，平均最大簇占比 37.9% → 31.0% |
| [伪簇监督三头](outputs/mnist_pseudocluster_heads/results_full/heads.csv) | 第 300 轮跨端头相对本端头平均 +0.06 个 ACC 百分点，相对原生头平均 −0.25 个百分点。300 轮通信约 114.13–114.17 MB |

另附冷启动、外部基线、关系信号强度、私有 KMeans 教师和教师刷新等前期实验。此前本地清理已移除 `mnist_feature_dose` 和 `mnist_teacher_audit` 的运行入口，本次保留两项的现存正式结果和可用说明。历史原始结果及其摘要按字节归档，部分清单包含原机器路径。

## 运行

在仓库根目录使用 Python 3.11+。原运行环境为 NumPy 1.26.4、PyTorch 2.7.1、torchvision 0.22.1、scikit-learn 1.5.1、SciPy 1.13.1 和 threadpoolctl 3.5.0。正式实验使用已有 MNIST 数据，以下命令下载原始公开数据并验证流程。

```powershell
python -B -c "from experiments.mnist_external_comparison.data import load_images; from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT; load_images(DEFAULT_OUTPUT / 'data', True, False)"
python -B -m experiments.mnist_dense_teacher.run --preset smoke --jobs 2
python -B -m experiments.mnist_public_cluster_audit.run --preset smoke --jobs 2
python -B -m experiments.mnist_pseudocluster_heads.run --preset smoke --jobs 2
```

重跑正式实验时，使用 `--preset full --jobs 4 --output <新的空目录>`。诊断默认使用仓库归档的双教师正式结果校验重放。建议保持与原运行相同的依赖版本。按 `completed.json`、`manifest.json` 和运行回执检查归档结果，通信量以单条轨迹上下行应用层序列化字节计。

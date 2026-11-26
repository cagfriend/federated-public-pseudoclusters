# MNIST 特征关系诊断

沿用可训练编码器实验的随机起点、种子 1501/1502、IID 和 Dirichlet α=0.1 划分、私有重建与聚类头训练。正式实验共 8 条 300 轮轨迹。512 个公共样本固定配成 256 条边，每轮每客户端抽取两批各 64 条边。

两组都使用公共样本真实数字产生的二元关系。oracle_feature 将关系放到正确的样本对上，shuffled_feature 在每个小批次内打乱目标并保持批内正负数一致。这是有标签机制诊断。学生损失使用归一化特征余弦相似度，同类损失为 1−相似度，异类损失为 max(相似度−0.5, 0) 的平方，按边平均。公共编码器 SGD 学习率沿用上轮 0.01 乘各客户端权重。私有重建为 Adam 0.001。

每个检查点记录训练图及独立测试样本匹配边上的真实同类和异类平均相似度、差值、编码器 KMeans ACC/NMI/ARI、原生头指标和逐客户端簇分布。测试边只参与评估。每轮记录私有及公共更新前后完整编码器参数的欧氏位移、公共损失、打乱位置数和耗时。两种位移均是各阶段净位移，受步数和优化器影响。

与上一实验的 local、oracle 曲线比较时需检查结果来源与配置。正式运行自动核对每组与旧 local 的输入摘要及初始模型摘要。诊断目标本地读入标签，不模拟通信。

```powershell
Set-Location 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat'
D:\anaconda\python.exe -B -m experiments.mnist_feature_pairs.run --preset full
```

中断后加 `--resume`。输出在 `outputs/mnist_feature_pairs/results_full`，包含曲线、两组配对差值与逐客户端原始记录。合成数据短测使用 `--preset smoke`。

# 本轮探索代码快照

- [compression/](compression/) 保存压缩、追加 4-bit 量化和隔轮交换的探索实现。
- [auxiliary/](auxiliary/) 保存附加关系、公共近邻图、本端约束重排与反向查询的探索实现。

这些文件按探索工作区原字节保存。模块内使用当时的仓库路径导入。在单独检出的实验环境中，将所需快照恢复到 `experiments/relation_research/` 后使用其中的入口。逐批运行的原始 manifest 记录各自的源指纹。当前正式训练用上一级的 [compression_study.py](../compression_study.py)。

[逐批实验结果](../../../outputs/mnist_anchored/research/)

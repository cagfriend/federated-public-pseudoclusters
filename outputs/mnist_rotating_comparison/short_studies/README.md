# 近期Anchored优化实验归档

四轮50/100轮完整筛选与两轮接线输出保存为ZIP，原始输出保持字节值。

- check2.zip、screen50.zip：多视图关系JSD与原Anchored/同计算零权重控制。
- neighbors2.zip、neighbors50.zip：互近邻确认、本端单候选正例与本端排序控制。
- top1_confirm100.zip：冻结单候选规则的100轮确认，补充Lossless及本端负例控制。
- negative2.zip、negative50.zip：低教师概率半难负例两种分位规则及原Anchored。

[summary.csv](summary.csv)有32条完整筛选/确认轨迹的末轮结果；[curves.csv](curves.csv)包含全部评估检查点。它们从ZIP内JSON直接生成，无真实标签调参或重新训练步骤。策略筛选使用固定的评估种子，因此这些种子不是独立测试集，未达到门槛的策略没有继续消耗新种子。

[archive_checksums.json](archive_checksums.json)记录归档/展示文件SHA；[published_code_checksums.json](published_code_checksums.json)只表示发布时源码值，不追溯声称早期研究已经有全运行期指纹。

[研究说明和代码索引](../../../docs/RECENT_OPTIMIZATION.md)。第三方论文镜像未包含；历史脚本保留原机器数据路径，当前主方法CLI可显式指定路径。

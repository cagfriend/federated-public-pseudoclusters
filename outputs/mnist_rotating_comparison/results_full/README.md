# 轮换聚合五方法300轮正式结果

五方法×两种子×IID/Dirichlet alpha=0.1，共20条完整轨迹。原始来源为用户运行的rotating_comparison300目录；发布未重新训练。

可直接浏览 [按划分汇总](aggregate_summary.csv)、[逐案例最终结果](summary.csv)、[检查点曲线](curves.csv)、[逐节点发送接收](node_traffic.csv)、[对三baseline配对表](paired.csv)、[分析](ANALYSIS.md) 和 [对比图](comparison_curves.png)。

[complete_run.zip](complete_run.zip)保存原目录的全部文件，包括runs下20条逐端指标/逐消息账本JSON和SHA回执。外部CSV、manifest.json、completed.json及ANALYSIS.md与原文件字节一致；对比图是发布时从CSV生成的派生产物。

校验：先用 [archive_checksums.json](archive_checksums.json)检查ZIP和展示文件；解压ZIP到新目录，再按completed.json检查runs和报告SHA。外部completed.json中的runs路径位于ZIP内，不是已经删去的结果。发布未改写原manifest，也未重算原回执。

环境、算法指纹、数据来源、轮换周期见[manifest.json](manifest.json)。原记录含运行机器路径，这是历史来源信息，复现请使用自己的--data-dir/--output参数。没有保存最终训练权重，不把指标归档当作模型检查点。

当前20条轨迹和5份报告SHA通过，同案例输入/初始编码器一致；核迁移、控制字节和端侧/网络计量均已核验。研究结论见[主页](../../../README.md)及[方法](../../../docs/METHOD.md)。

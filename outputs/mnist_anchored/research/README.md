# 短程探索与补充实验

每个 ZIP 包含对应运行的原始输出目录。可浏览的配对表与原始 ZIP 使用相同运行数据。[全部归档和文件的 SHA256](../archive_checksums.json)。

| 归档 | 内容 |
| --- | --- |
| [compression100.zip](compression100.zip)、[compression50.zip](compression50.zip) | Lossless、Lossless56 等压缩研究。50 轮归档是部分完成的初筛 |
| [alternate100.zip](alternate100.zip) | 隔轮交换稠密教师 |
| [aux50.zip](aux50.zip)、[aux50b.zip](aux50b.zip) | 共享私有近邻、平移、居中和均衡公共软伪簇 |
| [pairs50.zip](pairs50.zip)、[pairs100.zip](pairs100.zip) | 跨端投票选正负例和对应的本端控制 |
| [reverse50.zip](reverse50.zip) | 增加 64 个反向查询 |
| [anchored50.zip](anchored50.zip)、[anchored100.zip](anchored100.zip)、[anchored100_new.zip](anchored100_new.zip) | 本端约束重排的 50／100 轮筛选、复核和新种子验证 |
| [supplementary_300.zip](supplementary_300.zip) | 1501、1502、1513、1514 的补充 300 轮轨迹，共同种子的结果与正式配对归档一致 |
| [validation_smoke.zip](validation_smoke.zip) | 短程入口、对照和报告检查 |

[历史结论](../../../docs/RESEARCH_HISTORY.md) · [探索代码快照](../../../experiments/relation_research/history/)

发布版将本机绝对目录替换为可移植占位符，并重算对应的 manifest 和回执哈希。训练代码、指标、字节数和实验曲线保持原值。

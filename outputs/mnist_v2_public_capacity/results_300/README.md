# 最近中心 v2 与等容 v2 的公共容量分配对照

比较种子 1501、1502 的 300 轮轨迹。IID 和 Dirichlet α=0.1 使用随机公共池。长尾公共池的私有端也使用 Dirichlet α=0.1，公共池的十个类别频数为 150、100、75、55、42、32、22、16、12、8，类别与频数的对应关系随种子置换。所有运行使用同样的 $K=10$ 评估。

最近中心组复用 v2 训练流程，采用普通 KMeans 完成谱嵌入上的公共分配。等容组复用历史 v2 轨迹。两组的输入、初始模型和更新日程逐种子核对。IID 的末轮编码器逐种子一致。Dirichlet 0.1 随机池的平均 ACC 下降 0.76 个百分点，最差端均下降 1.90 个百分点。长尾池的平均 ACC 提高 1.85 个百分点，平均最差端下降 1.03 个百分点。

- [三场景均值](aggregate.csv) · [逐种子结果](summary.csv) · [相对等容的变化](paired_vs_equal.csv)
- [检查点曲线](curves.csv) · [公共划分刷新](public_refreshes.csv) · [配对指纹](provenance.csv)
- [实验配置和软件版本](manifest.json) · [原始运行与 SHA‑256](complete_runs.zip)

压缩包包含六条最近中心运行、两条历史长尾等容运行和逐文件校验和。四条历史随机池等容运行见 [历史 v2 完整归档](../../mnist_adaptive_consensus_v2/results_full/complete_run.zip)。历史等容轨迹保留公共 ARI，尾部三类匹配 F1 和逐簇容量字段在原始归档未记录的情况下留空。

使用根目录的 `Start-AdaptiveConsensus300.ps1` 可以在主入口重跑两种公共分配。完整命令见 [仓库主页](../../../README.md#复现)。

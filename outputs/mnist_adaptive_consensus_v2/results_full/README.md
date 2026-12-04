# 自适应公共共识锚定（Adaptive Consensus v2）300 轮正式 4 种子归档

本目录归档主方法 **`consensus_anchor_adaptive_v2`** 及其同协议对照（原方案 **`anchored_stateless`**、固定 **`consensus_anchor_knn`**）与同场景外部基线（**`Hetero-SSFL_rotating`**、**`Hetero-SSFL_fixed`**、**`FedMKD_fixed`**）在 `1501 / 1502 / 1503 / 1504 × IID / Dirichlet α=0.1` 下的完整 300 轮配对结果（每 10 轮轮换聚合节点，0 额外上行字节，0 状态迁移/重建链字节）。

- 内部方法报告：[按划分汇总](aggregate_summary.csv) · [逐种子末轮汇总](summary.csv) · [相对全部基线配对差值](paired_vs_baselines.csv) · [检查点曲线](curves.csv) · [逐端精度明细](clients.csv) · [公共池共识遥测](telemetry.csv) · [逐重设门控记录](center_choices.csv) · [逐轮逐端流量](node_traffic.csv)
- 外部基线 4 种子对齐报告：[外部方法按划分汇总](external_aggregate.csv) · [外部方法逐种子结果](external_summary.csv) · [外部方法检查点曲线](external_curves.csv)
- 对比曲线图：[comparison_curves.png](comparison_curves.png)
- 原始完整轨迹压缩包：[complete_run.zip](complete_run.zip)（含 24 条 300 轮完整轨迹 JSON、SHA 回执、逐消息网络账本与全部 CSV 报告）
- 校验命令（不解压、不训练）：

```powershell
python -B -m experiments.relation_research.verify_adaptive_archive --results outputs/mnist_adaptive_consensus_v2/results_full
```

所有 6 个对比方法均已逐种子逐划分校验 `inputs_sha256`、`initial.encoder`（同协议内部方法另校验每轮评估边调度）完全一致，运行环境统一为 `Python 3.12.7 + PyTorch 2.7.1+cu118 + NumPy 1.26.4`。

# 无状态单 8-bit 主协议 300 轮正式结果

包含 `anchored_stateless` 与 `pairgraph_local_stateless` 在 `1501 / 1502 × IID / Dirichlet α=0.1` 下的 8 条完整 300 轮轨迹（每 10 轮轮换聚合节点，0 4-bit 上行，0 迁移/重建链字节）。

- 可直接浏览：[按划分汇总](aggregate_summary.csv) · [逐案例结果](summary.csv) · [相对原版与基线配对表](paired_vs_original.csv) · [检查点曲线](curves.csv) · [逐节点流量](node_traffic.csv) · [对比图](comparison_curves.png)
- 原始完整归档：[complete_run.zip](complete_run.zip)（含 `runs/` 下 8 条完整轨迹与逐消息账本、SHA 回执及原始报告）
- 校验命令（不解压、不训练）：

```powershell
python -B -m experiments.relation_research.verify_stateless_archive --results outputs/mnist_stateless_8bit/results_full
```

同场景基线（`Hetero-SSFL_rotating`、`Hetero-SSFL_fixed`、`FedMKD_fixed` 及旧 4-bit+8-bit 版 `anchored_rotating`、`pairgraph_local_rotating`）位于 [outputs/mnist_rotating_comparison/results_full/](../../mnist_rotating_comparison/results_full/)；配对比较已逐案例验证 `inputs_sha256`、`initial.encoder` 与公共边调度完全一致。

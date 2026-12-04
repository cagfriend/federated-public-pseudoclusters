# 原无状态单 8-bit 协议的 300 轮结果

包含 `anchored_stateless` 与 `pairgraph_local_stateless` 在 `1501 / 1502 × IID / Dirichlet α=0.1` 下的 8 条完整 300 轮轨迹（每 10 轮轮换聚合节点，0 4-bit 上行，0 迁移/重建链字节）。

- 可直接浏览：[按划分汇总](aggregate_summary.csv) · [逐案例结果](summary.csv) · [与外部基线的配对表](paired_vs_original.csv) · [检查点曲线](curves.csv) · [逐节点流量](node_traffic.csv) · [对比图](comparison_curves.png)
- 原始完整归档：[complete_run.zip](complete_run.zip)（含 `runs/` 下 8 条完整轨迹与逐消息账本、SHA 回执及原始报告）
- 校验命令（不解压、不训练）：

```powershell
python -B -m experiments.relation_research.verify_stateless_archive --results outputs/mnist_stateless_8bit/results_full
```

同场景的三种 [外部基线](../../mnist_reference_baselines/results_300/) 包括轮换和固定 Hetero-SSFL，以及固定 FedMKD。配对已核对数据摘要、初始编码器与公共边调度。新主方法见 [自适应 KNN 300 轮对照](../../mnist_adaptive_knn/results_300/README.md)。

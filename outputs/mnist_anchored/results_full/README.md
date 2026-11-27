# Anchored 正式长程配对

Dirichlet α=0.1，种子 1501、1502，300 轮。逐轮曲线与提交 `0151a38a24ede577090358cc2001c59f67052a33` 的 GitHub ESD、NormExp、Self、Hetero-SSFL、FedMKD 归档配对。

- [summary.csv](summary.csv) 记录终点均值，[curves.csv](curves.csv) 记录各轮已评估检查点。
- [github_comparison.csv](github_comparison.csv) 记录同轮和 120 MB 内的对照，[github_budget_paired.csv](github_budget_paired.csv) 提供逐种子细节。
- [complete_run.zip](complete_run.zip) 保留完整输出目录，包括原始逐轮逐客户端 JSON、报文计数、指纹和校验回执。[校验清单](../archive_checksums.json) 同时记录归档和各内部文件的 SHA256。

发布版将本机绝对目录替换为可移植占位符，并重算对应的 manifest 和回执哈希。训练代码、指标、字节数和实验曲线保持原值。

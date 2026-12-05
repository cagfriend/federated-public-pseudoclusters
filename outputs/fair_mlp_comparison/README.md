# 公平本地对照（2 层纯 MLP）试验归档索引

本目录保存独立分支上纯 2 层 MLP 公平对照与 `w_rep` 消融的汇总报告与校验清单（原始逐轮轨迹 `runs/` 由 `.gitignore` 排除在 Git 外，仅本地留存以便断点续跑）。

## 目录清单

1. [results_50/aggregate_summary.csv](results_50/aggregate_summary.csv)：50 轮 2 种子（`1501,1502`）5 方法短程验证（`w_rep=0.5`, `ours_public_lr=3e-4`）：
   - `iid`：`adaptive_v2 = 61.82%`（`+3.23 pp` over `Self 58.59%`）、`Hetero-SSFL = 61.76%`、`FedMKD = 61.21%`
   - `dirichlet_0.1`：`adaptive_v2 = 35.77%`（`+1.36 pp` over `Self 34.40%`）、`FedMKD = 35.65%`、`Hetero-SSFL = 35.48%`
2. [results_300/aggregate_summary.csv](results_300/aggregate_summary.csv)：300 轮 4 种子（`1501..1504`）5 方法全量基线对比（`w_rep=0.5`）：
   - `iid`：`Self = 61.73%`、`Hetero-SSFL = 62.49%`、`FedMKD = 62.02%`、`adaptive_v2 = 61.13%`
   - `dirichlet_0.1`：`FedMKD = 35.54%`、`adaptive_v2 = 35.53%`（最差端 `25.35%`，相对 `Self 19.53%` **`+5.83 pp`**）、`Hetero-SSFL = 34.85%`、`Self = 34.16%`、`anchored_stateless = 32.48%`
3. `adaptive_v2` 4 种子 300 轮 `w_rep` 五档消融（其余超参同上）：
   - [results_300_v2_wrep000/aggregate_summary.csv](results_300_v2_wrep000/aggregate_summary.csv)（`w_rep=0.00`）：`dirichlet_0.1 = 36.27%`（worst `23.62%`）、`iid = 43.22%`（塌缩）
   - [results_300_v2_wrep005/aggregate_summary.csv](results_300_v2_wrep005/aggregate_summary.csv)（`w_rep=0.05`）：`dirichlet_0.1 = 36.80%`（worst `27.67%`）、`iid = 57.68%`
   - **[results_300_v2_wrep01/aggregate_summary.csv](results_300_v2_wrep01/aggregate_summary.csv)**（**最佳 `w_rep=0.10`**）：`dirichlet_0.1 = 37.54%`（worst **`29.26%`**，NMI `0.370`，ARI `0.228`）、`iid = 61.79%`（worst **`57.61%`**，NMI `0.592`，ARI `0.477`）
   - [results_300_v2_wrep025/aggregate_summary.csv](results_300_v2_wrep025/aggregate_summary.csv)（`w_rep=0.25`）：`dirichlet_0.1 = 36.05%`（worst `26.88%`）、`iid = 60.68%`

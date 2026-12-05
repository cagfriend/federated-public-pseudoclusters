# 公平本地对照（卷积骨干）研究探针归档索引

本目录保存 `exp/conv-fair-comparison` 分支在单端结构筛选与 6 端异构联邦探针阶段实测得到的原始结果（仅保留完整跑通并校验的数据；原始 `runs/` 轨迹目录由 `.gitignore` 排除）。

## 文件清单

1. [probe_single_client_50r.csv](probe_single_client_50r.csv)：单端 `Self` 50 轮消融（`seed=1501`, `w_rep=0.1`, `ae_epochs=5`, `N=250` 与 `N=500`）：
   - 对比了 `MLP2`、玩具 `k3 (8-16)`、`DCEC-lite 3层`、不同上采样解码器（`bilinear / nearest / mlp / ConvTranspose2d`）、下采样（`stride=2 / MaxPool / AvgPool`）、空间汇聚（`7x7 / 4x4 / 1x1 GAP`）、卷积核（`5-5 / 5-3 / 4-4 / 7-5`）、残差细化（`stem_res / refine3x3`）、归一化（`GN4 / GN1 / None / flat_LN`）与激活（`ReLU / SiLU`）。
2. [probe_federated_publr_50r.csv](probe_federated_publr_50r.csv)：6 端异构联邦 50 轮对照（`seed=1501`, `capacities=[250,500,750]*2`, `widths=[128]*3+[256]*3`, `w_rep=0.1`）：
   - `iid`：`Conv2_GN4_2448 + adaptive_v2 (ours_public_lr=1e-3)` 达 **`65.34%`**（最差端 **`63.40%`**，相对 `Conv Self +6.82 pp`，相对 `MLP2 + adaptive_v2 +5.08 pp`）。
   - `dirichlet_0.1`：`Conv2_GN4_2448 + adaptive_v2 (ours_public_lr=1e-3)` 达 **`37.74%`**（最差端 **`24.30%`**，相对 `Conv Self +5.58 pp`，相对 `MLP2 + adaptive_v2 +5.51 pp`）。

*(注：300 轮 4 种子全量 5 方法对照尚未在卷积分支运行；可随时通过 `Start-FairConv300.ps1` 或 `python -B -m experiments.fair_conv_comparison.run` 启动。)*

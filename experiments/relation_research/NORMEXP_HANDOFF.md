# NormExp-ESD 改进方案与 300 轮完整实验启动说明

> 完整300轮更新：NormExp总体ACC43.18%，低于旧ESD43.83%；非IID平均较旧ESD+0.43pp，但仍比Self低1.12pp。建议保留旧ESD为主方法，NormExp作为局部公平性消融，不能以100轮结果宣称长期负迁移已解决。完整结果目录：runs/normexp_all5_full_20261126_232833。

## 1. 改进内容（0 额外字节，保留原 ESD 可对比）

仅修改聚合端两步算术，客户端模型、私有训练、Adam(1e-3)/EMA(0.99)/4 步公开更新与 8-bit/4-bit 报文结构**完全不变**（300 轮单轨迹字节严格上界仍为 **94,835,510 B ≈ 94.84 MB < 120 MB**）：

1. **逐端指数平均行和归一化（`beta=1`）**：跨端平均前，每端的 `exp((cos-1)/0.1)` 与 `exp((co-1)/0.1)` 分别除以该端自身的平均行和，消除单类塌缩端因余弦整体偏高导致的隐式权重霸权。
2. **无监督公共可靠度加权**：仅用已收到的公共报文计算 `std(cosine) × H(mean_membership) / log(K)`（不读取任何真实标签，0 额外字节），对其他 5 端加权聚合。

原有 `--family esd` 完整保留，且可通过 `--include-esd` 在同一次完整实验中与 `NormExp-ESD` 严格配对。

## 2. 短程复核证据（100 轮，未运行 300 轮）

### 2.1 分量消融（1501/1502，第 100 轮）
- 仅归一化（`norm_only`）：非 IID 相对旧 ESD **+1.55 pp**，但 IID **−3.23 pp**（整体 −0.84 pp）。
- 仅可靠度加权（`weight_only`）：IID 几乎无损（−0.10 pp），但非 IID **−0.56 pp**、最差端 **−5.23 pp**。
- 半归一化（`half_norm`，`beta=0.5`）：IID −1.38 pp、非 IID −0.28 pp。
- **两者结合（`normexp_peers`）**：1501/1502 非 IID **+1.30 pp**，总均值与旧 ESD 持平（−0.03 pp），4/4 案例全部高于纯 self。

### 2.2 全 8 案例 100 轮结果（含未参与筛选的独立新 seed 1507/1508）

| 案例 | NormExp ACC | 相对旧 ESD | 相对纯 Self | 最差端相对 Self | 相对联合 Shuffled |
|---|---:|---:|---:|---:|---:|
| 1501 IID | 56.70% | −3.43 pp | +3.84 pp | +6.00 pp | — |
| 1501 非 IID | 36.68% | −0.25 pp | +1.63 pp | +0.55 pp | — |
| 1502 IID | 53.39% | +0.72 pp | +1.42 pp | +0.55 pp | — |
| 1502 非 IID | 35.59% | **+2.85 pp** | +0.52 pp | +4.80 pp | — |
| **1507 IID（新）** | 49.78% | **+0.23 pp** | −0.10 pp | −0.20 pp | +2.36 pp |
| **1507 非 IID（新）** | 35.86% | **+1.71 pp** | +3.18 pp | +5.25 pp | +5.49 pp |
| **1508 IID（新）** | 55.32% | **+6.67 pp** | +3.00 pp | +4.95 pp | +6.96 pp |
| **1508 非 IID（新）** | 32.02% | **+1.15 pp** | +0.19 pp | +3.70 pp | +2.99 pp |
| **新 seed 4 案例均值** | **43.24%** | **+2.44 pp** | **+1.57 pp** | **+3.43 pp** | **+4.45 pp** |
| **全 8 案例均值** | **44.42%** | **+1.20 pp** | **+1.71 pp** | **+3.20 pp** | — |

实际轨迹诊断（seed 1507/1508 非 IID 第 100 轮，student 1）证实：旧 ESD 中低熵客户端在 co 通道的逐 query 份额最高达 **56.4%**，`NormExp-ESD` 将其压回 **27.1%**。

**风险边界**：1501 IID 上相对旧 ESD 低 3.43 pp（仍显著高于 self +3.84 pp）；100 轮短程优势能否保持到 300 轮，仍以本次完整训练为准。

## 3. 完整 300 轮启动指令（由用户执行）

### 方案 A（推荐，省时）：仅跑 `ESD Self` + `NormExp-ESD`，与你刚跑完的 300 轮 `esd_controls_full_20261126_050737` 同初态直接对照
```powershell
Set-Location 'D:\dsh playground\federated-public-pseudoclusters'
$python = 'D:\anaconda\python.exe'
$data = 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat\outputs\federated-public-pseudoclusters\outputs\mnist_external_comparison\data'
$out = "D:\dsh playground\runs\normexp_full_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$env:PYTHONPATH = (Get-Location).Path
$env:LOKY_MAX_CPU_COUNT = '16'

& $python -B -m experiments.relation_research.validated_distill `
  --family normexp --rounds 300 --allow-full --jobs 4 `
  --seeds 1501,1502 --partitions iid,dirichlet_0.1 `
  --max-bytes 120000000 --data-dir $data --output $out

if ($LASTEXITCODE -ne 0) { throw "训练退出码：$LASTEXITCODE" }
```

### 方案 B（一站式五方法全表 + 曲线图）：同目录一次跑齐 `Self / 旧 ESD / NormExp-ESD / Hetero-SSFL / FedMKD`
```powershell
Set-Location 'D:\dsh playground\federated-public-pseudoclusters'
$python = 'D:\anaconda\python.exe'
$data = 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat\outputs\federated-public-pseudoclusters\outputs\mnist_external_comparison\data'
$out = "D:\dsh playground\runs\normexp_all5_full_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$env:PYTHONPATH = (Get-Location).Path
$env:LOKY_MAX_CPU_COUNT = '16'

& $python -B -m experiments.relation_research.validated_distill `
  --family normexp --include-esd --rounds 300 --allow-full --jobs 4 `
  --seeds 1501,1502 --partitions iid,dirichlet_0.1 `
  --external-baselines Hetero-SSFL,FedMKD `
  --max-bytes 120000000 --data-dir $data --output $out

if ($LASTEXITCODE -ne 0) { throw "训练退出码：$LASTEXITCODE" }
```

- 若想扩展到 4 个 seed（更稳健），把 `--seeds 1501,1502` 改为 `--seeds 1501,1502,1507,1508`。
- 中断续跑：保持同一个 `$out` 与完全相同参数，追加 `--resume`。
- 产物：`summary.csv`、`paired.csv`、`budget_comparison.csv`、`curves.csv`、`comparison_curves.png`、`comparison_final.png`、`plots/*.png`。

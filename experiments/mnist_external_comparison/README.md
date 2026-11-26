# MNIST 300 轮外部通信对照

正式配置使用种子 1401 和 1402、IID 和容量约束的 Dirichlet α=0.1、512 张公共图像、2,000 张独立测试图像。6 个客户端的私有容量依次为 250、500、750、250、500、750。每个客户端使用原生 28×28 灰度图和 128/256 异宽 MLP。公共样本和私有样本从官方训练集无重叠地抽取。同一划分及种子的六条轨迹共享数据和预热后的编码器。全图 D 继承快照筛选，三个图档使用同一个筛选结果和相同初始聚类头。外部方法的视图使用轻微平移与像素噪声。

每轮同步一次，训练 300 轮。Hetero-SSFL、FLESD、FedMKD 保留上一轮紧凑消息路径。全图 D 的三张嵌套图分别有 256、1,024、2,048 条边。三个图档的每端公共预算都是两步，每步 64 条边。私有频数校正、全程间隔保护和公共学习率保持相同。运行器逐轮核对公共预算，并用全量打分核对 D 生成的每条关系。

## 在 PowerShell 运行

```powershell
Set-Location 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat'
D:\anaconda\python.exe -B -m experiments.mnist_external_comparison.run --preset full --download
```

首次运行自动下载 MNIST。已有 `MNIST/raw` 数据时，可用 `--data-dir` 指定包含 `MNIST` 子目录的位置。中断后在原命令末尾加 `--resume`，已完成的整条轨迹会保留，当前未保存的轨迹从头重跑。默认正式结果目录是 `outputs/mnist_external_comparison/results_full`，可用 `--output` 指定新目录。短测使用 `--preset smoke` 和合成数据，无需下载。

## 看结果

- `checkpoints.csv` 记录第 200 和 300 轮的测试聚类 ACC、逐客户端最差 ACC、最大簇占比和累计上下行字节。
- `paired.csv` 记录每个图档相对外部方法的 ACC 差值和少传字节，也包含三档图之间的配对差值。负的 `bytes_saved` 表示该图多传的字节。
- `curves.csv` 每十轮记录一次，另外记录第 0 轮。
- `runs/*.json` 保留数据划分、逐轮流量、图覆盖、教师同簇比例和逐客户端聚类指标。`codec_audit.json` 记录紧凑传输的两轮轨迹复核。`statuses.csv` 逐条保留完成状态。

以同一 KMeans 评估流程计算公共外部对照用的聚类 ACC。全图 D 的原生聚类头另记 ACC 和最大簇比例。通信为应用层消息，按实际远端收件数计量，公共图像预置。结果原样列出差值，不设置 ACC 容忍阈值。

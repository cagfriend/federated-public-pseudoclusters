# ESD、Hetero-SSFL与FedMKD完整通信/ACC对照

## 默认四组（需要在命令中指定两个外部基线）

- ESD Self：同蒸馏算法的纯本地控制，0通信字节。
- ESD Peers：已筛选的跨端候选，每条六客户端300轮应用层字节上界94,835,510。
- Hetero-SSFL：仓库既有MNIST MLP适配，SimSiam+公共核对齐。
- FedMKD：仓库既有MNIST MLP适配，BYOL+多教师注意力蒸馏/全局对齐。

2 seeds × IID/Dirichlet0.1 × 4组 = 16条轨迹。原基线算法不为120MB预算做有损压缩或截断训练。
统一私有/公共/测试样本ID、编码器初始权重、128/256资源档位、无AE预训练，以及private-fit KMeans评价（seed+101*client）。各算法保留自身训练损失、优化器与更新次数，不宣称计算预算完全相同。
FedMKD全局模型也正确使用784维灰度输入；两基线使用原有MNIST无损CompactWire。该协议只缩减不被消费的核矩阵区域，保留已用张量逐字节一致。
两个方法是仓库适配版本，不是其原论文ResNet/VGG实验的完整复现。由于当前冷启动和统一KMeans种子，旧归档基线分数不直接替代本次对照。

## 比较指标和产物

- curves.csv：每个场景/方法/检查点的编码器聚类ACC（0–1）、NMI/ARI、最差客户端、累计bytes；ESD原生头另列，外部基线native列留空。
- paired.csv：相同seed/划分/轮次，ESD vs self/Hetero/FedMKD的ACC百分点差、最差端差、双方字节与节省字节（baseline_bytes-method_bytes）。
- summary.csv：完整末轮平均ACC、最差端、平均/最大字节、是否低于指定预算。
- budget_comparison.csv：每个方法最后一个预算内真实评估点的轮次/ACC/字节，与完整末轮并列。外部方法在预测下一次固定结构通信将越过预算时多评估一次，不提前停训、不插值、不取最好测试ACC。
- comparison_curves.png：轮次-ACC、轮次-通信字节、通信字节-ACC三联图；方法颜色一致，零通信self用末轮点。
- comparison_final.png：末轮ACC和累计字节柱状对照。
- plots/：逐seed与划分的三联图，避免平均结果掩盖负迁移。
- manifest.json、runs/*.json和.sha256.json、completed.json：配置、源代码/数据/环境校验及完成回执。

120MB上限只强制用于ESD及其内部对照。Hetero/FedMKD保留完整真实计账，即使超过120MB也继续300轮，并标注预算外。这里的bytes与仓库一致，是应用层序列化模拟字节，非TCP/TLS、重传或公共图像预置成本。

## 完整启动（由用户执行；助手只做2轮集成自检）

~~~powershell
Set-Location 'D:\dsh playground\federated-public-pseudoclusters'
$python = 'D:\anaconda\python.exe'
$data = 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat\outputs\federated-public-pseudoclusters\outputs\mnist_external_comparison\data'
$out = "D:\dsh playground\runs\esd_controls_full_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$env:PYTHONPATH = (Get-Location).Path
$env:LOKY_MAX_CPU_COUNT = '16'
& $python -B -m experiments.relation_research.validated_distill `
  --family esd --rounds 300 --allow-full --jobs 4 `
  --seeds 1501,1502 --partitions iid,dirichlet_0.1 `
  --external-baselines Hetero-SSFL,FedMKD `
  --max-bytes 120000000 --data-dir $data --output $out
if ($LASTEXITCODE -ne 0) { throw "训练退出码：$LASTEXITCODE" }
~~~

若之前ESD完整实验已启动/完成，保留它，不覆盖。可以另选新输出目录，在上述命令加--external-only，只补两个基线（8条轨迹）；完成后合并两组结果做比较。外部only输出本身没有ESD配对，paired表需有ESD结果后再合并。
--resume只在同一新输出目录、同样源码/配置/环境下跳过已完成轨迹，不恢复中间轮。加入基线后请勿拿旧ESD目录直接resume，新manifest严格记录新增对照。
--no-plots可只保留CSV；已有D:/anaconda环境含matplotlib3.9.2。
新增代码仍在opt/tier0-cross-client分支，未commit/push。

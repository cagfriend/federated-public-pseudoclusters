# ESD本地关系蒸馏：短程证据与用户完整实验交付

## 推荐方向及边界

推荐入口：experiments.relation_research.validated_distill，--family esd。
这是FLESD启发的异构本地关系蒸馏，不是完整FLESD复现：保留私有AE，没有SimCLR，没有FIFO队列，没有服务器全局学生或模型权重下发。
论文来源：https://arxiv.org/html/2109.14611v1 （式5、6、8、10）。

保持6客户端、512公共图、128/256编码器、IID/Dirichlet0.1、原私有KMeans评估口径；不换公共KMeans/核读出来夸大编码器效果。
公共训练改为Adam(lr=.001)、EMA候选编码器(.99)、4次公开更新。256查询仍每轮使用一次，只是从两批128查询变四批64；128条固定边重复两遍。私有AE及固定私有伪标签头训练不改。
每端8bit余弦和软归属各先指数化，再对其他5端平均，分别按行归一化，再各占0.5混合。下行保留原行最大值缩放的8bit分布。
EMA只提供KL候选key，KL在线query反传；固定边损失仍双端反传。本候选不是只增加公共头训练步数。

## 已完成的短程证据

参数固定后新增seed1505/1506复核；没有运行300轮。

| 案例 | 轮数 | 编码器ACC相对旧跨端基线 | 相对同算法纯self | 编码器最差端相对self |
| --- | ---: | ---: | ---: | ---: |
| 1501 IID | 100 | +9.983pp | +7.267pp | +9.300pp |
| 1501 非IID | 100 | +4.900pp | +1.883pp | +4.000pp |
| 1502 IID | 100 | +1.633pp | +0.700pp | +0.150pp |
| 1502 非IID | 100 | -1.450pp | -2.333pp | +2.700pp |
| 原四案例平均 | 100 | +3.767pp | +1.879pp | +4.038pp |
| 新1505 非IID | 60 | +2.942pp | +1.617pp | +4.900pp |
| 新1506 非IID | 60 | +3.092pp | +2.142pp | +3.850pp |
| 新两案例平均 | 60 | +3.017pp | +1.879pp | +4.375pp |

这是明确的平均短程信号及弱端改善，不是每个场景都改善的保证。1502非IID仍是负迁移案例，完整试验重点看它。原生头较旧SGD基线的大幅改善含本地优化因素，不能全归因跨端；主要判断来自同优化预算纯self对照。
多次探索性查看MNIST测试指标已披露，不能称无偏最终测试。准确率是无监督聚类Hungarian匹配ACC，不是有监督分类准确率。
证据来自research_runs/qflesd100_confirm与distill60_seeds1505_1506；回执及所有轨迹SHA已检查。EVIDENCE_SUMMARY.json提供精确数值。

## 通信约束

上界 = 11510 + 300*(312560+3520) = 94835510字节（94.836 MB） < 120000000。
这是每个seed/划分下、一个方法六客户端300轮的累计应用层模拟序列化字节，非所有对照和所有seed总和。含当前报文头/固定通道控制报文；不含预置公共图像、TCP/TLS及重传。
纯self/local控制计账0字节且不使用其他客户端teacher。默认完整比较只跑纯self与候选两个臂，不重跑可信的旧基线。
预算预检查固定架构及保守上界；实际训练每轮检查120MB，完成后再核对。编码器层公共更改也可能影响固定通道delta字节，不能说每个报文字节内容完全相同，只说结构和严格上界相同。

## 用户启动指令（助手尚未运行）

PowerShell：

~~~powershell
Set-Location 'D:\dsh playground\federated-public-pseudoclusters'
$python = 'D:\anaconda\python.exe'
$data = 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat\outputs\federated-public-pseudoclusters\outputs\mnist_external_comparison\data'
$out = "D:\dsh playground\runs\esd_full_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
$env:PYTHONPATH = (Get-Location).Path
$env:LOKY_MAX_CPU_COUNT = '16'
& $python -B -m experiments.relation_research.validated_distill `
  --family esd --rounds 300 --allow-full --jobs 4 `
  --seeds 1501,1502 --partitions iid,dirichlet_0.1 `
  --max-bytes 120000000 --data-dir $data --output $out
if ($LASTEXITCODE -ne 0) { throw "训练退出码：$LASTEXITCODE" }
~~~

data-dir是data父目录，不是MNIST/raw。代码保持CPU单线程/worker；不用切GPU。
新目录必须为空。中断后使用同一输出目录和同样参数，加--resume；仅跳过完整保存、SHA验证且配置相同的轨迹，不恢复中间轮。不要为resume重新生成不同$out。
--include-negative可增加联合打乱教师行和固定边目标的负对照；它不是仅破坏跨端部分，也不保证梯度幅度一致。
--include-baseline可额外重跑local_only/旧跨端基线，默认不启用以避免重复已有可信结论。
--family mixed是另一个保守混合候选的备用试验：std权重为启发式非真实教师质量，50轮信号更一致，但100轮净收益较小，新seed弱端表现也不如esd，因此没有作为首选。

## 输出与判断

manifest.json固定代码依赖SHA、配置、版本及预算。runs/*.json保存逐轮账本和评估，配套.sha256.json支持完整轨迹恢复。curves.csv的ACC为0–1；百分点增益=(peer-self)*100；completed.json为完成回执。
看qflesd_1e3_peers与qflesd_1e3_self的末轮/后段编码器ACC、最差端、NMI/ARI和单端塌缩指标，不凭峰值。原生头另看，尤其1502非IID及原生头最差端的负迁移。
助手已完成单测及2轮入口回归，原始科研文件/归档保持原样；当前分支opt/tier0-cross-client，新增代码未commit/push。

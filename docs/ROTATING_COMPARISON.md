# 历史五方法轮换对照的运行设计

## 实验组
- anchored_rotating：原Anchored，每10轮轮换聚合者。
- pairgraph_local_rotating：原双教师+本端排序，每10轮轮换，额外近邻编号不上传。
- Hetero-SSFL_rotating：原Hetero+完整前轮核迁移，同调度直接baseline。
- Hetero-SSFL_fixed：原Hetero，固定端0。
- FedMKD_fixed：原FedMKD，固定端0。

默认1501/1502 × IID/Dirichlet alpha=0.1 × 五方法 × 300轮，20条轨迹。宽度128/256、容量250/500/750、公共512图、测试2000图。相同初始模型和数据；不用Self作为主baseline。两个种子仅为初步证据，不据此宣称统计显著。

## 轮换和公平处理
第1–10轮端0，第11–20轮端1，依次循环；300轮每端聚合50轮，29次切主。三轮换方法采用同一调度。固定成员、全员在线、同步可靠内存序列化，不是分布式选举或真实网络故障实验。

新方法切主时重新注册图、元数据，收全量4-bit关系并重建差分基准，全部计费。Hetero切主时把完整512×512 float32前轮目标核从旧节点序列化迁移到新节点，每次约1MiB加头，逐字节校验后继续原训练；保留其一轮滞后教师。全核迁移是指定baseline方案，不宣称是Hetero迁移压缩最优；可另研究按需核块或重计算。

固定Hetero/FedMKD保留原算法与CompactWire，完整运行300轮，不在120MB处截断。新方法保留112候选、原损失和无损DEFLATE。总压缩字节随选中聚合者及轨迹改变，不预设变化小于0.5%。切主通知和ACK计入控制开销。

## 峰值口径
网络总字节每包计一次；端侧发送+接收在两个端各计一次，因此端侧合计=网络总字节的两倍。1MB=1000000B。
- peak_node_cumulative_bytes：所有节点中最大累计发送+接收，长期瓶颈主指标。
- peak_node_round_bytes：所有节点和轮次中最大单轮发送+接收，瞬时峰值；轮换不必然降低它。
- node_traffic.csv逐轮逐节点记录发送、接收、当轮、累计、峰值与聚合者。curves.csv在检查点含两项峰值。
- migration_bytes和control_bytes分别记录核迁移及切主通知；逐消息来源、目的、轮次与实际字节保存在轨迹JSON。

不预设峰值必然下降2/3，须根据异构包大小、压缩率、迁移实测。

## 预算和自检
新方法保守上界按每轮都重新建链及1024B控制计费：11510+300*(362320+11510+1024)=112467710B<120000000B。本端排序也预留了Anchored图报文空间，因此统一上界偏宽，不是实际流量。

单测默认使用合成 smoke 语料，无需下载 MNIST；设置环境变量 `MNIST_DATA_ROOT` 可对真实数据跑同一组检查。已完成六轮覆盖全部六聚合节点：4-bit整数聚合值正确；Anchored/本端排序与固定原实现逐点评估、初始化和边调度一致；轮换/固定Hetero逐点指标和训练统计一致；迁移核逐字节检查通过。结果仅限短程确定性CPU模拟，不代表300轮或故障情况下已验证。

## 用户运行
入口：python -B -m experiments.relation_research.rotating_comparison

一键脚本 `Start-Rotating300.ps1` 不再写死本机路径，需显式给数据目录与解释器：

~~~powershell
./Start-Rotating300.ps1 -DataDir <MNIST_DATA_ROOT> -Python <python.exe> [-Output <dir>] [-Resume]
~~~

未给 `-DataDir` 时会读取环境变量 `MNIST_DATA_ROOT`；两者都没有或缺少 `MNIST/raw` 时脚本直接报错退出，不静默使用他人路径。
参数：--allow-full --rounds 300 --jobs 4 --rotation-period 10 --seeds 1501,1502 --partitions iid,dirichlet_0.1 --data-dir MNIST_DATA_ROOT --output EMPTY_OUTPUT
默认最多100轮，300需--allow-full。首次输出须为空。中断后相同命令加--resume，只跳过完成且通过代码/配置/数据/SHA校验的整条轨迹，未完成轨迹从头重跑。

## 产物
manifest.json：依赖指纹和版本；runs：完整轨迹、消息账本、SHA回执；curves.csv：检查点ACC/最差端/NMI/ARI/总字节/单端峰值；summary.csv：逐种子末轮结果；aggregate_summary.csv：按划分和方法汇总；paired.csv：对三个baseline同种子同轮差值及字节/峰值节省；completed.json：报告校验。

[当前自适应与固定 KNN 300 轮结果](../outputs/mnist_adaptive_knn/results_300/README.md) · [外部基线历史数据表](../outputs/mnist_reference_baselines/results_300/README.md)

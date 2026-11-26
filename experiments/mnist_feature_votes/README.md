# MNIST 特征关系的跨端投票

固定 512 张公共图、256 条配对边，公共编码器基础学习率 0.1，每端乘用原有权重。每轮各客户端先私有重建和固定伪标签头部训练，再用更新后的模型快照生成全部硬关系。学生执行两次各 64 边的特征余弦损失更新，正边使用 1−余弦，负边使用 max(余弦−0.5, 0) 的平方。聚合票为同簇票数除以 6，按票比例加权这两项损失。

| 方法 | 目标 | 通信 |
| --- | --- | --- |
| aggregate | 临时聚合者汇总六端硬关系 | 现有协议的真实序列化上下行字节，含注册和控制消息 |
| self | 使用各自快照的 0/1 关系 | 零 |
| shuffled | 回放同场景 aggregate 的逐轮票数，在学生每批内打乱目标与边对应 | 离线诊断，零 |

正式实验为种子 1501、1502，IID 和 Dirichlet α=0.1，300 轮，共 12 条轨迹。每组起点、采样顺序、图和公共更新次数相同。编码器持续更新，每轮全量生成教师关系。测试及公共真值标签仅供观察投票质量和评估样本对。时钟为本机顺序模拟，聚合者固定为客户端 0。

主对照是 aggregate 对 self，同时看 aggregate 对 shuffled 和已有的纯本地、0.1 真值关系曲线。第 200、300 轮及末段曲线要分别查看编码器 KMeans ACC、最差客户端 ACC、簇占用、测试对同异类相似度差与累计通信。聚合票精度与召回率逐轮保存在 vote_quality.csv。每次运行含完整逐端评估、逐轮位移和时间。全部关系生成采用全量计算。

已有参照位于 `outputs/mnist_feature_dose/results_full/curves.csv`，其中 rate=0.0、method=local 为纯本地，rate=0.1、method=oracle_feature 为真值关系。正式运行会核验真值轨迹摘要、起点、输入和公共采样顺序。

```powershell
Set-Location 'C:\Users\tjp\Documents\Codex\2026-10-14\new-chat'
D:\anaconda\python.exe -B -m experiments.mnist_feature_votes.run --preset full
```

中断后加 `--resume`。结果位于 `outputs/mnist_feature_votes/results_full`。合成数据短测使用 `--preset smoke`。

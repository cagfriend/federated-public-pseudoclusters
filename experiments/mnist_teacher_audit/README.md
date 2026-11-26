# MNIST 教师信号诊断

重放已有 aggregate 训练，分别在第 1、5、10、20、50、100、200、300 轮的私有更新后、公共更新前，旁路评估原生头硬关系、私有特征 KMeans 硬关系与特征余弦分数。KMeans 使用训练引擎已有的配置，特征信号以温度 0.1 的指数变换逐客户端计算后再平均。每种信号分别记录本端与其他五端均值的平均精确率、排名前 10% 精确率和图上正例比例；排名边界同分按随机打破并列的期望计算。标签仅用于离线评估。

每轮核对重放教师票与历史记录，结束核对初始状态、公共采样顺序和最终编码器摘要；历史文件通过完成标记校验。全部检查通过后写出 CSV 与完成标记。诊断阶段没有实际传输新信号，也没有比较新的学生训练轨迹，因此无法单凭此实验估算通信量或证明 ACC 提升。`diagnostic_seconds` 包含公共与私有特征提取、KMeans 拟合及预测，不能作为单个信号独立成本。

在项目目录运行 `D:\anaconda\python.exe -B -m experiments.mnist_teacher_audit.run --preset full`。输出默认位于 `outputs/mnist_teacher_audit/results_full`，已存在非空输出时请选择新的 `--output`。需要原 MNIST 数据与已完成的 `outputs/mnist_feature_votes/results_full`。`--preset smoke` 使用合成数据进行流程检查。

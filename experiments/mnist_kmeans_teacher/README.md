# 私有特征 KMeans 教师训练对照

在 MNIST 随机初始化、512 个公共样本、256 条匹配边、300 轮的原配置下，对比 native_aggregate、kmeans_aggregate、kmeans_self。每轮私有更新后，KMeans 教师在各端私有特征上独立拟合 10 个中心，预测公共样本所属中心并生成同簇位。两个聚合组沿用既有自适应差分和全量编码协议，本端组不通信。所有组使用相同公共边采样与学生特征损失，不使用公共标签训练。种子 1501、1502，IID 与 Dirichlet 0.1，共 12 条轨迹。

输出 curves.csv、clients.csv、paired.csv、teacher_rounds.csv 和逐轨迹 JSON。教师位的真值统计仅供离线诊断。teacher_seconds 包含整轮全部客户端教师生成，KMeans 的 fit_predict 耗时另列，含拟合、预测和关系生成。传输量为内存模拟协议序列化的应用层字节，含上下行注册和控制，不含公共数据预先分发及网络协议开销。运行耗时为顺序本机模拟，不能直接解释成并行系统墙钟。

正式运行 `D:\anaconda\python.exe -B -m experiments.mnist_kmeans_teacher.run --preset full`，中断续跑追加 `--resume`。正式运行要求存在原始 MNIST 及 `outputs/mnist_feature_votes/results_full`，对聚类头组逐轮检查历史教师位和最终模型摘要。已有非空输出目录需要使用 `--resume` 或另选 `--output`。结果默认保存到 `outputs/mnist_kmeans_teacher/results_full`。

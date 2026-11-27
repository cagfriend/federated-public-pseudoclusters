# 归一化指数聚合复核：预先冻结的设计

保留现有validated_distill.py、poe_distill.py与所有既有结果。只新增normalization_study.py，复用poe.train_arm的完整训练流程，唯一训练改动为dense教师聚合。私有AE/头、Adam .001、EMA .99、4次公开更新和固定4bit通道不改。

必须纠正：先前测量来自20轮私有AE，不是实际ESD过程；global mean-exp share不同于逐query平均实际权重；那不是已证明因果。1503–1506均在旧探索中使用过，新阶段用1507/1508。可靠度std×公共簇边际熵只是无监督启发式，不是正确性标签。

候选：beta=1+w=heuristic复刻normexp；norm_only beta1均匀w；weight_only beta0启发w；half_norm beta0.5启发w。每端指数矩阵乘w_j / mean_row_sum(E_j)^beta，再跨端平均/按行归一化；beta0.5保留部分证据规模，可能减轻1501IID损失。self与原始ESD直接调用原函数不改变IEEE路径。

先进行100轮：1501/1502×IID/非IID的三个分量消融（norm_only,weight_only,half_norm）；复用已完成同长度ESD/self/normexp作为参考，并核对初态、输入hash和采样。并行100轮：全新1507/1508×两划分，esd_self/esd_peers/normexp/联合shuffled。没有300轮完整训练。

预先接受标准：50与100轮非IID均值相对原ESD有正提升；100轮非IID提升希望>=1pp；1502非IID相对同算法self不再明显负迁移；整体平均不能以明显牺牲IID为代价（相对ESD下降超过0.5pp则不直接推荐，正提升>=0.3pp更佳）。平均非IID最差端相对旧ESD不下降超过1pp，相对self不系统下降。新seed检验是否保留效果，不靠单一峰值。

诊断记录：实际训练输入的per-query贡献平均、先验权重、指数平均行质量、簇边际熵、余弦std、量化下发前教师熵；不把它当学生熵/真实质量。诊断由已收报文计算，不增加通信。字节300轮保守上界94835510，实际每轮仍严格<120000000。短入口硬限制<=100。

联合shuffled破坏teacher行对应和固定边目标，包括后者的自身贡献，并不保证梯度幅度一致。跨端收益以同优化纯self与原ESD对照为主。

这是探索性筛选，重复使用MNIST测试指标，最终不称无偏独立测试。新seed结果用于验证冻结候选，若据此继续改参数要再增加未用seed复核。

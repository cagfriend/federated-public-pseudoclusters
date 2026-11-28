# Tier-0 分支交付

分支：opt/tier0-cross-client。原实验源码与归档不修改。入口：python -B -m experiments.tier0_opt.run。

## 重要修正

原伪簇头每轮更新一次，共300步；伪簇标签每10轮刷新。原全图传输是8-bit余弦，serialize_array的kind=4是消息类型，不是4-bit精度。减少位宽属于有损量化，非无损带宽回收。

## 两种模式

- heads：保持原编码器轨迹，比较native、self_public、peers_baseline、peers_tier0。对照头每轮2048对、学习率head_lr×public_weights；新头默认每轮1步、8192对、统一学习率0.0125。该默认是保守候选，并非已确认收益最优。head_steps=8、head_lr=0.1的早期试跑出现明显下降，不作为推荐启动配置。
- dense：配对原跨端教师与候选教师。候选在各客户端分布上先做温度3的平滑，再按私有容量的倒数平方根加权聚合；编码器公共梯度范数裁剪为1。平滑发生在平均前，非平均后。没有实现PCGrad或私有梯度投影。此模式含一条基线训练和一条候选训练，彼此初始状态和公共边次序强制匹配。

heads模式不应用dense模式的平滑、加权、裁剪；两类干预分开评估。所有改动沿用原序列化结构，不含位宽压缩。

## 参数和输出

--mode heads|dense；--preset full|smoke；--jobs 4；--rounds 300；--seeds 1501,1502；--partitions iid,dirichlet_0.1。
heads参数：--head-steps（可0以停用公共头更新）、--head-pairs、--head-lr、--pseudo-period。
dense参数：--teacher-smooth（1停用平滑）、--teacher-weights uniform|capacity、--public-clip（0停用裁剪）。
--max-bytes 120000000：每条六客户端轨迹的累计应用层字节，严格小于上限；heads包含额外全图和伪簇交换，dense逐臂检查。上限在轨迹结束时检查，不是逐包预算调度器。两条dense对照运行的合计实验流量不是单条部署预算。
输出目录必须为空；当前入口不支持resume。产物：manifest.json、runs/*.json、heads.csv或dense.csv、completed.json。ACC列为0–1比例，gain_pp列为百分点。heads.csv的total_bytes为整条轨迹最终总字节（各检查点重复该值），不是检查点累计量。

## 推荐启动（由用户执行）

PowerShell：先进入仓库根目录，使用本机 Python 解释器（仓库不绑定具体安装路径）；`--data-dir` 指向包含 `MNIST/raw` 的父目录，而不是 `MNIST/raw` 本身。


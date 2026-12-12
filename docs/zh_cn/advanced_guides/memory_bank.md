# 特征库的拟合与保存

PatchCore 从正常样本提取局部特征，选取代表性子集用于最近邻搜索。PaDiM 则为不同空间位置估计高斯分布。两者在推理时都需要训练集产生的状态。

1. 在训练集上提取特征，记录预处理设置和骨干网络权重。
2. 检查 [MemoryBankADModel](../../../baoiad/models/base_ad_model.py) 子类如何实现 `build_memory_bank()`，确认拟合已完成。
3. 保存后在新进程加载，用相同图像核对分数和异常图。若输出不一致，先核对拟合状态和输入尺寸。

导出时可用 `python -m baoiad capabilities --method patchcore` 查询所需状态。

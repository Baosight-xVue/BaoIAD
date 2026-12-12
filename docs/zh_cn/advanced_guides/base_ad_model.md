# 检测器基类与前向模式

[BaseADModel](../../../baoiad/models/base_ad_model.py) 在默认前向路径中调用 `extract_feat` 提取特征，再按 `mode` 分发。

| 模式 | 默认行为 |
| --- | --- |
| `tensor` | 返回提取的特征 |
| `loss` | 调用检测头的 `loss`，返回损失字典 |
| `predict` | 调用检测头的 `predict`，生成逐样本结果 |

自定义检测器可以重写前向过程。[颜色距离示例](../../../examples/custom_method/reference_color.py)展示了如何把分数和异常图写入数据样本。若预测依赖训练集统计量，请同时检查[特征库](memory_bank.md)的保存和加载。

# 异常检测模型接口

`BaseADModel` 继承自 MMEngine 的 `BaseModel`。模型接收图像和数据样本，按 `mode` 计算训练损失、生成预测或返回中间张量。新增模型时，先核对输入是否已归一化，再把图像分数和异常图写入对应的 `ADDataSample`。

[英文接口与示例](../../en/advanced_guides/base_ad_model.md)

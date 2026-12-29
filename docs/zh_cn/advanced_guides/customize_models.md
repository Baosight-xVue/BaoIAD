# 自定义模型

## 多优化器设置

某些方法需要对不同组件使用不同的学习率：

```python
optim_wrapper = dict(
    projector=dict(
        optimizer=dict(type='Adam', lr=0.001),
    ),
    discriminator=dict(
        optimizer=dict(type='Adam', lr=0.0001),
    ),
)
```

## 自定义钩子

```python
from baoiad.registry import HOOKS
from mmengine.hooks import Hook


@HOOKS.register_module()
class MyCustomHook(Hook):

    def after_train_iter(self, runner, batch_idx, data_batch, outputs):
        # 每次训练迭代后的自定义逻辑
        pass
```

## 冻结控制

```python
model = dict(
    type='RD',
    backbone=dict(...),
    freeze_backbone=True,     # 冻结骨干网络（默认）
)
```

## 选择扩展接口

先在配置的 `custom_imports` 中导入注册模块，再通过 `type` 选择实现。外部扩展可参考[自定义检测器](../../../examples/custom_method/README.md)。下表链接到完整代码示例。

| 扩展内容 | 注册表 | 建议检查 |
| --- | --- | --- |
| [检测器](../../en/advanced_guides/add_custom_model.md) | MODELS | 训练损失、预测字段与权重重载 |
| [骨干网络](../../en/advanced_guides/add_custom_backbone.md) | MODELS | 输出顺序、通道和下采样倍率 |
| [损失函数](../../en/advanced_guides/add_custom_loss.md) | MODELS | 梯度是否到达预期参数 |
| [数据集](../../en/advanced_guides/add_custom_dataset.md) | DATASETS | 图像、掩码与类别的对应关系 |
| [数据变换](../../en/advanced_guides/add_custom_transform.md) | TRANSFORMS | 图像和掩码的空间变换是否同步 |
| [指标](../../en/advanced_guides/add_custom_metric.md) | METRICS | 按类别统计或合并统计的方式 |
| [钩子](../../en/advanced_guides/add_custom_hook.md) | HOOKS | 调用时机、优先级和作用范围 |
| [可视化](../../en/advanced_guides/add_custom_visualizer.md) | VISUALIZERS | 异常图尺寸、显示范围和输出位置 |

# 自定义损失函数

损失模块通过 `MODELS` 注册。以 [MSELoss](../../../baoiad/models/losses/mse_loss.py) 为例，可按配置构造并检查标量结果。

```python
import torch
from baoiad.registry import MODELS

loss = MODELS.build(dict(type='MSELoss', reduction='mean', loss_weight=0.5))
value = loss(torch.tensor([1.0, 3.0]), torch.tensor([1.0, 1.0]))
assert value.item() == 1.0
```

接入新的损失函数时，在模块上添加 `@MODELS.register_module()`，并通过配置的 `custom_imports` 加载模块。在检测头中核对预测与目标的形状、归约方式和损失权重，避免重复取平均。

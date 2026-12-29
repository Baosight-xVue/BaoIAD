# 推理

## 使用 tools/test.py

```bash
python tools/test.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py \
    runs/patchcore/best.pth
```

## 编程式推理

```python
from baoiad import register_all_modules
from mmengine.config import Config
from mmengine.runner import Runner

# 应用入口建议显式注册。Registry.get/build 仍支持懒加载，
# 因此未显式调用该函数的旧编程式用法仍可按需解析组件。
register_all_modules()

cfg = Config.fromfile('configs/patchcore/patchcore_wrn50_256_mvtec_strict.py')
runner = Runner.from_cfg(cfg)
runner.load_checkpoint('runs/patchcore/best.pth')
runner.test()
```

## 解读结果

| 字段 | 类型 | 描述 |
|------|------|------|
| `pred_score` | float | 预测异常分数（越高越异常） |
| `pred_anomaly_map` | Tensor (1, H, W) | 预测像素级异常图 |

## 保存异常图

在测试配置中开启 `ADVisualizationHook`，将图像、掩码和异常图保存到工作目录。使用已有的预测张量时可以直接调用 `ADVisualizer`。参见[可视化参数与示例](../../en/user_guides/visualization.md)。

```python
default_hooks = dict(
    visualization=dict(type='ADVisualizationHook', enable=True),
)
```

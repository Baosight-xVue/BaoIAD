# 导出与部署验证

查询 PatchCore 需要保存的特征库、可导出的网络组件和可选后端。

```bash
python -m baoiad capabilities --method patchcore
```

`graph_components_by_model` 列出特定检测器的导出组件，`candidate_backends` 列出可尝试的后端。已有的验证记录见 `validated_backends` 和 `validation_receipts`。要确认导出结果，请在目标设备和运行环境中用 `baoiad val` 核对预测。

## 哪些部分可以导出？

- **DRAEM、FastFlow** 可以尝试将网络和评分过程一起导出为一个计算图。
- **PatchCore** 可以导出特征提取网络。计算异常分数时，BaoIAD 仍需检索训练时建立的特征库。
- **AA-CLIP、CFM** 可以分阶段导出网络组件，由 BaoIAD 调用各个组件。
- **MuSc** 只有 `MuScAuthorDeployDetector` 支持导出 CLIP 视觉编码器。评分时仍需按原顺序提供同一类别的全部图像。其他 MuSc 检测器沿用原生推理流程。
- **AnoVL、SAA+、VLM-AD** 分别依赖测试时自适应、多模型协作和文本生成与解析，需在原生环境中运行。

## 在 CPU 上核对预测

```bash
python examples/ganomaly/quick_demo.py
```

脚本生成 GANomaly 原生包和 TorchScript 包，逐张比较分数和异常图。随后，它在内存中将一个分数增加 0.1，检查验证程序能否识别这处差异。

| 命令 | 用途 |
| --- | --- |
| `baoiad export` | 按配置打包网络、拟合状态和预处理信息 |
| `baoiad predict` | 对单图、目录或结构化输入运行部署包 |
| `baoiad val` | 用相同输入核对原生包与导出包 |
| `baoiad benchmark` | 在指定设备上测量部署包耗时 |

## 阅读报告

只运行来源可信且已核验的完整制品包。配置和注册模块可以执行 Python 代码，`--trusted-checkpoint` 仅控制权重反序列化。代码许可见 [LICENSE](../../../LICENSE) 和 [第三方说明](../../../NOTICE)，外部权重与数据沿用各自的许可条件。

`baoiad val` 区分 exact（同形状、类型和数值）、bitwise（另核对字节）和 within_tolerance。max_relative 仅对非零参考值计算，零参考差异另计。first_outside 为首个超差元素的零基坐标。graph_calls 计入成功返回的图调用，unexecuted_graphs 标记未调用的组件。解析结果时同时查看 execution_scope 和 native_remaining_components。整组评分意外中断后须重新加载模型。

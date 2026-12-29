# 常见问题

## 为什么方法数量不同？

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。 `baoiad capabilities` 列出候选部署组件。`tools/benchmark.py` 的 `--methods all` 只选择[基础清单](../../../baoiad/method_inventory.py)中的 37 种方法。

## 如何选择配置？

`_strict` 表示配置以参考实现为目标。比较两个实现时，还需核对训练设置、预训练权重、索引、输入图像与评分流程。配置入口见[模型库](../model_zoo.md)。

## 怎样核对部署结果？

[部署指南](../user_guides/deployment.md) 介绍核验命令。结果表中的逐位一致要求形状、类型和字节均相同。容差通过允许指定范围内的浮点差异。

## 如何复查实验？

[结果目录](../../../results/README.md) 列出两张表的字段和范围。数据集、预训练权重、参考实现以及部分运行时依赖需单独准备。

## 配置加载或模型注册失败怎么办？

在运行命令的同一 Python 环境中执行 `python tools/check_install.py --offline`，核对依赖和配置的 `custom_imports`。使用可选适配器时，按[安装说明](../../adapters.md)准备依赖与本地权重。更多错误见[故障排查](../../en/notes/troubleshooting.md)。

## 如何提交新方法？

提供配置、参考来源、许可说明和测试。提交前分别检查模型构建、预测和重载结果，并同步中英文使用说明。参见[贡献指南](../../en/notes/contributing.md)。

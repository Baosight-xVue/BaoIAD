# 工具箱概览

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。

## 仓库范围

- [`baoiad/method_inventory.py`](../../baoiad/method_inventory.py) 列出 37 种基础方法；`python tools/benchmark.py --protocol author-reference --methods all` 选择这 37 种方法。
- [`configs/`](../../configs/) 下的方法 README 提供配置入口和方法特有说明。
- [`docs/alignment/`](../alignment/) 记录实现来源、差异、运行前置条件和已知局限。
- [论文核验结果](../../results/README.md) 列出每种方法核对的字段、部署范围与修正前后记录。基础方法的[历史清单](../alignment/method_status.json) 另行保留。

BaoIAD 不随仓分发数据集、预训练权重或所有可选依赖。用户需按原始条款获取外部资产。

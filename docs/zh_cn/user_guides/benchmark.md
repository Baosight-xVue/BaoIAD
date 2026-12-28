# 基准测试

## 基本用法

```bash
python tools/benchmark.py --protocol author-reference \
    --data_root data/mvtec_ad \
    --methods patchcore rd \
    --categories all \
    --output runs/benchmark_results.json
```

## 命令行参数

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `--data_root` | 必需 | 数据集根目录路径 |
| `--methods` | `patchcore rd` | 空格分隔的方法名列表。只传入配置时由路径推断 |
| `--categories` | `bottle` | 要基准测试的类别 |
| `--config` | 自动检测 | 覆盖配置路径 |
| `--output` | `results/benchmark.json` | JSON 输出路径 |
| `--timeout` | `3600` | 每次（方法, 类别）运行的超时秒数 |

`--methods all` 指九个家族的 37 种基础方法。示例使用作者协议，其中部分配置使用测试集进行验证。独立选轮次时请另划验证集。

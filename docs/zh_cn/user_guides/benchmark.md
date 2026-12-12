# 基准测试

基准测试与部署共用 51 项方法清单。`--methods all` 选择全部条目，按输入目录匹配数据。CFM 需要配对的 RGB 和 XYZ，RAD 与 FoundAD 使用配置指定的类别组合。请按本地权重和[依赖](../get_started.md)选择方法。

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
| `--methods` | `patchcore rd` | 空格分隔的方法名列表 |
| `--categories` | `bottle` | 要基准测试的类别 |
| `--config` | 自动检测 | 覆盖配置路径 |
| `--output` | `results/benchmark.json` | JSON 输出路径 |
| `--timeout` | `3600` | 每次（方法, 类别）运行的超时秒数 |

指定 GPU 时，在命令前设置 `CUDA_VISIBLE_DEVICES`。并行运行多个任务时，为每个任务指定不同的 `--work-dir-root` 和 `--output`。

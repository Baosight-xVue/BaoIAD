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

## 推理耗时

```bash
python tools/benchmark_speed.py --methods patchcore,rd --gpu 0 --data-root data/mvtec_ad --output work_dirs/speed.json
```

该工具仅计时前向调用。部分算法使用模拟特征库，输出中的 `state_policy` 表示这一策略，`forward_mode` 记录调用方式。测量已训练模型的部署耗时应使用已核验的部署包和 `baoiad benchmark`。详见[速度测试参数](../../en/user_guides/speed_benchmark.md)。

## 评价结果

先核对类别、图像数量和选模方式，再比较图像级和像素级指标。计算 AU-PRO 时还需核对假阳性率积分上限。各方法核验过的字段见[结果说明](../../../results/README.md)，指标定义见[评价指南](../../en/user_guides/evaluate_results.md)。

评估和测速脚本共用默认配置选择逻辑，结果中的 `config` 记录实际配置。单独测试一种方法时可用 `--config` 指定配置文件。测速前选定前向模式，预热和计时均使用同一模式。PatchCore 用 10,000 个模拟局部特征建立检索索引。比较耗时前请核对 `forward_mode`，`tensor` 或 `bare` 模式可能不含评分。

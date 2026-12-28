# BaoIAD 1.2.0 · 工业异常检测工具箱

[English](README.md) · [中文文档](docs/zh_cn/index.rst) · [发布包](https://github.com/Baosight-xVue/BaoIAD/releases/tag/v1.2.0)

BaoIAD 基于 MMEngine，将不同方法的训练、统计拟合和异常评分接入同一接口。复现时，按图像标识核对参考实现的输出。部署时，比较导出组件与宿主端联合推理的结果，用中间张量和调用记录定位差异。

## 方法与验证结果

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。 `tools/benchmark.py --methods all` 选择[基础方法清单](docs/zh_cn/model_zoo.md)。其余方法见[可选适配说明](docs/anomalib14.md)。

- [复现结果](results/reproduction.csv) 按方法列出评估设置、同状态指标和逐位核验字段。未核验的字段单独标注。
- [部署结果](results/deployment.csv) 记录每种方法在一个类别全部测试图像上的六种格式核验。294 个组合的指定输出均通过容差检查，其中 225 个逐位一致。各组合的导出组件、宿主端处理及复用情况见[字段说明](results/README.md)。

## 安装

在本仓库根目录运行。以下示例已在 Python 3.11 环境验证。首次安装需要联网，安装后两个例子均可离线运行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
```

Linux 用户如需指定 CPU 版 PyTorch，可在最后一步之前执行 `python -m pip install -c .github/constraints/ci-cpu.txt --index-url https://download.pytorch.org/whl/cpu torch torchvision`。Windows PowerShell 可通过 `.\.venv\Scripts\Activate.ps1` 激活环境，自有算法的三条 Python 命令见下文。

## 网络组件与精确导出

- [PatchCore ONNX 精确一致模式](PATCHCORE_ONNX.md) 支持 Amazon WR50 编码器。默认使用标准模式，指定 `--onnx-mode exact` 可启用精确模式。Linux x86-64 CPU 环境下须先构建随包提供的 AuthorConvB1 算子。检索和评分保留在宿主端。
- [网络组件导出](NETWORK_COMPONENTS.md) 包含计算图分块、加载和调用检查。六种格式的实际执行范围取决于方法和后端，PatchCore 的精确模式开关只适用于上述 ONNX 配置。
- [逐图核验](DEPLOYMENT_CHECKS.md) 说明如何核对图像分数、异常图与组件调用记录。

使用 X2Paddle 1.6.0 转换 PaddlePaddle 模型时，建议单独配置转换环境。该工具依赖 onnx.mapping，本次在 ONNX 1.17.0 下通过转换测试。可用 BAOIAD_PADDLE_CONVERTER_PYTHON 指定转换环境中 Python 的绝对路径。PatchCore ONNX 精确模式的构建环境见 PATCHCORE_ONNX.md。

## 例 1 · 运行内置 GANomaly

```bash
python examples/run_existing/quick_demo.py --output-root work_dirs/ganomaly_demo
```

脚本生成 4 张正常训练图、2 张测试图和缺陷掩膜，调用仓库内的 GANomaly 做两次 CPU 参数更新。随后标准测试入口重载刚生成的 checkpoint 并执行推理。脚本还导出 TorchScript 网络，在 CPU 上重新加载，沿用原生评分逻辑，对同两张图核对分数和异常图，最后把一个分数人为增加 0.1，检查验证器能否检出偏差。每次运行有独立的输出目录，终端会打印 checkpoint、部署制品和预测结果的位置。这个配置用于演示接口。[示例代码与运行说明](examples/run_existing/README.md)

**用真实权重运行 SuperSimpleNet。** 以作者 ICPR 分支的 Carpet 类别为例，先准备 MVTec AD、该分支发布的 Carpet 权重，以及配置所用的 torchvision WRN-50-2 骨干权重缓存。ICPR 固定版源码为作者仓库提交 [`60d1e742`](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4)，该提交给出的作者权重归档是 [Google Drive 文件 `1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5`](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing)。按作者说明解压后，Carpet 权重的路径为 `weights/0/mvtec/carpet/weights.pt`，SHA-256 应为 `d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274`。

设置路径后先核对哈希，再运行单类推理：

```bash
export BAOIAD_DATA_ROOT=/path/to/datasets    # 包含 mvtec_ad/carpet/test
export SSN_CARPET_WEIGHT=/path/to/weights/0/mvtec/carpet/weights.pt
(
set -e
python - "$SSN_CARPET_WEIGHT" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

digest = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if digest != "d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274":
    raise SystemExit(f"Carpet 权重校验失败：SHA-256 {digest}")
PYTHON
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline --work-dir work_dirs/ssn_icpr_carpet \
  --cfg-options "model.release_checkpoint=$SSN_CARPET_WEIGHT"
)
```

这份作者权重由 `SuperSimpleNetReleaseDetector` 读取。默认评估器 `AnomalyDetectionMetric` 使用 BaoIAD 通用 AU-PRO@0.30。上述 Carpet 例子覆盖 117 张测试图，该配置的通用 AU-PRO 为 92.66%。按类别等权汇总全部 15 类、1,725 张图，通用 AU-PRO 为 90.63%，同一预测在历史作者协议下为 91.09%。复核作者协议时使用 `supersimplenet_256_mvtec_icpr_release_author.py`。JIMS 发布分支另有配置和权重。

## 例 2 · 添加自己的算法

```bash
python examples/custom_method/make_demo_data.py
python tools/test.py examples/custom_method/demo_config.py --cpu --offline --work-dir work_dirs/custom_method_demo
python examples/custom_method/verify_demo.py
```

1. 在 [reference_color.py](examples/custom_method/reference_color.py) 中查看 `ReferenceColorDetector`。它用 `@MODELS.register_module()` 注册，以像素颜色到参考颜色的距离生成异常图，以图中最大距离生成图像分数。把这里的计算换成自己的前向过程即可沿用后续评估。
2. 在 [demo_config.py](examples/custom_method/demo_config.py) 中用 `custom_imports` 指向模块，并把 `model.type` 设为注册名。模型为每张图返回一个 `ADDataSample`，包含 `pred_score` 和 `pred_anomaly_map`。
3. 打开 `work_dirs/custom_method_demo/predictions/scores.json`。四条记录各自关联一张异常图和一张可视化图，可检查从输入到预测的对应关系。[完整扩展示例](examples/custom_method/README.md)

## 其他示例与核验

| 任务 | 命令 | 预期结果 |
|---|---|---|
| 训练与导出 | `python examples/run_existing/quick_demo.py` | GANomaly 两次更新，重载原生和 TorchScript 制品 |
| 注册自有模型 | `bash examples/custom_method/run_demo.sh` | 写出并检查逐图结果 |
| 同状态核验 | `python examples/uniad/verify_uniad_receipts.py` | 两个分支的记录通过，直接核对 Cable 样本的字节 |
| 发现部署偏差 | `python examples/run_existing/deployment_regression.py` | 相同输入通过，人为扰动被拒绝 |
| 单图误差定位 | `python examples/aa_clip/compare.py` | 重现修复前 202 个超差像素 |

只运行来源可信且已核验的完整制品包。配置和注册模块可以执行 Python 代码，`--trusted-checkpoint` 仅控制权重反序列化。代码许可见 [LICENSE](LICENSE) 和 [第三方说明](NOTICE.anomalib14)，外部权重与数据沿用各自的许可条件。

`baoiad val` 区分 exact（同形状、类型和数值）、bitwise（另核对字节）和 within_tolerance。max_relative 仅对非零参考值计算，零参考差异另计。first_outside 为首个超差元素的零基坐标。graph_calls 计入成功返回的图调用，unexecuted_graphs 标记未调用的组件。解析结果时同时查看 execution_scope 和 native_remaining_components。整组评分意外中断后须重新加载模型。

真实数据、权重、索引和方法专用依赖需另行准备。请遵守相应的许可条款。

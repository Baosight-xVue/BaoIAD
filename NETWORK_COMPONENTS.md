# 核验一个真实网络组件

当需要核对编码器、教师网络、解码器或特征映射器时，可用 `baoiad.deploy.network_blocks` 导出该子模块。先选定负责计算的模块，再用作业回执核对它在每个批次中是否执行。若只导出特征描述器，结论就限于描述器与其宿主流水线。

## 计算在哪里执行

接口接收一个已加载权重的 `eval()` 模块。导出时用合成输入记录 ATen 运算、依赖关系、张量形状与步幅，将权重按 SHA-256 单独保存。每个固定形状对应一个独立目录。后端图通过自定义算子传递各块的中间激活，算子借助 PyTorch 的 ATen 执行实际计算。重新加载后无需原模型对象，也不读取图像标识或预测缓存。

| 格式 | 图执行环境 | 块内运算 |
| --- | --- | --- |
| ONNX | ONNX Runtime 的 CPU 执行提供程序 | ATen CPU |
| OpenVINO | CPU 插件及 Python 扩展 | ATen CPU |
| PaddlePaddle | Paddle 静态图与 C++ 扩展 | ATen CPU |
| Core ML | Apple Silicon 上的 CPU_ONLY 自定义层 | ATen CPU |
| TensorRT | TensorRT 插件及 CUDA 流 | ATen CUDA |

该路径需要 PyTorch、对应格式的运行时、图文件、算子描述与权重。单独复制后端图不能运行。TensorRT 的块间数据通过 GPU 传递，Python 接口还会进行主机与设备间的输入输出拷贝。预处理、未导出的分支、检索、校准和评分由原流水线按实际边界执行。完整图的标准导出、TorchScript 和 [PatchCore ONNX](PATCHCORE_ONNX.md) 使用各自的原有入口。

## 最小示例

安装兼容的 PyTorch 和 OpenVINO 后，在新的输出目录运行以下示例。这里使用随机权重，实际核验时将 `encoder` 换为已恢复并固定状态的目标模块。

```python
import torch
from torch import nn
from baoiad.deploy.network_blocks import export_component, load_component

torch.set_num_threads(1)
encoder = nn.Sequential(
    nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 4, 1),
).eval()
digest = export_component(
    encoder, (1, 3, 32, 32), "encoder-ov",
    method="example", component="encoder", format="openvino",
)
runner = load_component("encoder-ov", expected_sha256=digest, trusted=True)
image = torch.randn(1, 3, 32, 32)
with torch.inference_mode():
    expected = encoder(image)
    observed = runner(image)
    assert torch.equal(expected.contiguous().view(torch.int32),
                       observed.contiguous().view(torch.int32))
print(runner.receipt())
```

只加载可信来源的制品与本地扩展。另存导出函数返回的摘要，供后续独立进程核对。摘要能发现文件变化，不能证明来源可信。合成输入检查通过后才生成 `verified.json`。重载时检查运行设置、图、参数和扩展摘要。组件还未调用或块调用不全时，`receipt()` 会报错。它只反映当前实例的调用情况。

## 其他后端

OpenVINO 直接注册 Python 扩展。其余四种格式在安装对应 SDK 的机器上分别构建本地库。下面各命令相互独立。SDK 的头文件、共享库、设备架构和运行时版本需匹配。导出和重载时均传入 `library_dir="local-ops"`。

```bash
python -m baoiad.deploy.network_blocks.build onnx local-ops --include "$ORT_INCLUDE"
python -m baoiad.deploy.network_blocks.build paddle local-ops
python -m baoiad.deploy.network_blocks.build coreml local-ops
python -m baoiad.deploy.network_blocks.build tensorrt local-ops --arch sm_80
```

ONNX 需要带 `onnxruntime_c_api.h` 的头文件目录。Paddle 使用其 C++ 扩展构建工具。Core ML 使用 macOS 的 Xcode 命令行工具。TensorRT 需要 CUDA 编译器和 TensorRT 开发库，可用 `--include` 和 `--library-path` 指定位置。示例中的 `sm_80` 对应测试端的 A100。切换后端或更换扩展版本时建议使用独立进程。

## 核对 TensorRT 导出偏差

在原生端使用的 CUDA 设备上加载组件，保留卷积和矩阵乘的精度设置，再调用 `export_component`。若参考端在 CPU 上完成检索和评分，应在执行组件后将特征送回 CPU。比较修复前后的结果时，保留最初的原生输出与图像顺序，避免把参考端的变化误判为部署端的改进。

有些组件在同一块间缓冲区传递特征图和单个数值。若先放单个 FP32 数值，后续特征图的起始地址可能偏移 4 字节。新导出时按各张量元素数可整除的最大 2 的幂降序排列内部切片，保证上下游使用相同的顺序。模型输入、最终输出、算子和权重保持不变。已有制品继续按保存的顺序读取，重新导出才会采用新排列。

## 核验完整类别

1. 固定检查点、数据清单、模型配置、设备、线程、精度和批量。将同一原生状态分别加载为参考端和候选端。只在候选端将对应模块替换为加载后的组件。
2. 当前接口支持单个固定形状的 FP32 输入和由 FP32 张量组成的输出树。末批形状不同需单独导出，按实际形状选择图。对多输入、跨图状态、适配轮次或专用评分流程，应明确记录额外的宿主逻辑。
3. 给两端提供同一类别的全部测试图像。分别保留每批图像标识、组件调用增量、预测张量与权重摘要，逐图检查字段是否齐全、有限、同形状、同类型。按字节检查逐位一致，另按参考值和既定绝对、相对容差判断数值偏差。重复访问单列。
4. 合成输入只能检验接口和导出图。实际结果取决于组件范围与运行环境。使用相同 ATen 内核的配对结果不能推断后端原生算子、整网转换、独立部署或速度表现。也不能据此推断所有方法均支持通过同一条 CLI 命令导出。

该接口为单组件复用入口。批量核验中使用的历史专用算子、跨设备配对和分阶段评分需保留各自的配置和记录。核验已有 `DeploymentBundle` 时见[逐图核验说明](DEPLOYMENT_CHECKS.md)。

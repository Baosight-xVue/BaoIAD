# 逐图核验部署结果

先确定要比较的模型状态、类别、测试清单和输出字段。部署图可以只接管网络中的一部分。记录实际执行的组件及宿主端保留的计算，才能判断核验结果适用于哪条部署路径。

## 核验已有部署包

以下示例假设模型输出图像分数和异常图，并以 `encoder` 为导出组件。根据方法调整字段和组件名称。只对来源可信的检查点、配置、运行模块和本地扩展使用相应加载选项。

```bash
python -m baoiad val --reference native --model exported \
  --source-manifest inputs.json --device cpu --threads 2 --batch-size 1 \
  --require-graph encoder --field pred_score --field pred_anomaly_map \
  --require-bitwise --output comparison.json
```

- `--require-bitwise` 要求每张图的所有指定输出均存在、有限，形状、数据类型和按逻辑顺序读取的字节相同。两侧同时缺少字段也会报错。指定组件必须在每个对应批次中产生实际调用。未指定组件时检查候选包中注册的全部组件。
- 默认容差判断使用原生值作为相对误差基准，绝对容差为 `1e-6`，相对容差为 `1e-5`。按容差检查时可去掉 `--require-bitwise` 和所有 `--field` 选项。查看报告里的 `all_within_tolerance`、`all_bitwise`、`rows` 和组件调用记录。
- 原生与部署包须使用相同方法、检查点、检测器和推理配置。每个方法按其公开的预测字段核对。只有图像分数的方法无需构造异常图。
- 每次验证只覆盖这次提供的输入。需要声称整类通过时，另行核对数据集版本、该类别完整测试清单、文件摘要、唯一图像标识和实际顺序。算法需要上下文、分组评分或多轮支持集时，先还原对应协议。重复访问只增加调用次数。

命令行核验会在同一进程分别加载两个实例，检查候选组件的调用。两侧默认使用相同批量，也可显式指定参考批量。普通投影验证器核对两侧批次。两种接口都不会自动重置随机状态。需要独立复现时，在两个进程中分别载入模型并控制种子、批次和设备，再比较逐图输出。

CutPaste 的已拟合检查点新增均值和逆协方差两个缓冲区。旧检查点允许同时缺少二者，单侧缺失会被拒绝。重载后仍须确认存在可用的拟合状态。

常规 TorchScript 加载保留默认模式。对已经验证的图可在推理、验证或计时命令中加 `--torchscript-mode exact`。批量变化时，`baoiad.deploy.bundle.reexport_torchscript` 支持用训练集正常样本同时准备完整批和尾批。每个网络组件按自己实际收到的首维选择执行图。模型本身必须支持这些输入。PatchCore 的 ONNX 编码器及宿主评分见 [专用说明](PATCHCORE_ONNX.md)。

## 单独导出学习得到的输入投影

下面以一个普通卷积为例。先把 `components` 换成当前模型的实际模块路径和输入形状。其余网络、检索、后处理和评分由原生宿主完成。验证器还会比较该层的输入输出摘要，并独立重载两个宿主模型。

```python
from baoiad.deploy.bundle import DeploymentBundle
from baoiad.deploy.projection import export, prepare, validate_projection

native = "native"
model = DeploymentBundle(native, device="cpu", trusted=True)
components = {"teacher.model.0": [[3, 256, 256]], "student.model.0": [[3, 256, 256]]}
prepare(model.native.model, components, model.identity["manifest_sha256"], "projection-weights")
del model
export("projection-weights", "torchscript", "projection-ts")
report = validate_projection(
    native, "projection-ts", "class/test", target="torchscript",
    fields=["pred_score", "pred_anomaly_map"], device="cpu", trusted=True,
)
print(report["scope"]["converted"], report["scope"]["runtime_calls"])
print(report["all_within_tolerance"], report["projection_and_outputs_bitwise"])
```

`prepare` 和 `export` 要求全新目录。多分辨率卷积可逐个声明形状。普通卷积路径使用 FP32。每个投影制品按一张图执行，原生模型仍按指定批量完成后续计算。带打包顺序或分组累加要求的投影可用 `projection.packed.PackedProjection` 显式适配，需核验原模型所用权重、张量排列和精度。特殊作者运行环境、配对输入、在线适配和支持集处理应由各自的调用程序保留。

## 可选运行时

下面的命令使用机器上已有的工具链。为每个插件指定独立的新输出目录。头文件、共享库、运行时和 C++ ABI 必须配套，编译选项以实测环境为准。

```bash
python -m baoiad.deploy.projection.build onnx --include "$ORT_INCLUDE" --output build/ort
python -m baoiad.deploy.projection.build openvino --include "$OV_INCLUDE" --library "$OV_LIBRARY" --output build/ov
python -m baoiad.deploy.projection.build paddle --output build/paddle
python -m baoiad.deploy.projection.build tensorrt --arch sm_80 --output build/trt
python -m baoiad.deploy.projection.build coreml --output build/apple
```

| 目标格式 | 导出时的 writer | 验证时的 loader | 执行条件 |
|---|---|---|---|
| TorchScript | 默认 | 默认 | CPU |
| ONNX | 默认 | 默认 | ONNX Runtime 的 CPU 提供程序，指定 plugin |
| OpenVINO | 默认 | 默认 | CPU FP32，指定 plugin |
| PaddlePaddle | paddle_backend.writer(plugin) | paddle_backend.load | Paddle JIT CPU，指定 plugin |
| TensorRT | tensorrt_backend.writer(plugin) | tensorrt_backend.load | 在匹配的 NVIDIA GPU 上构建并重载引擎，指定 plugin |
| Core ML | coreml_backend.write_coreml | coreml_backend.load | macOS CPU_ONLY，指定 plugin |

表中的模块位于 `baoiad.deploy.projection`。将命令打印的本地库路径传给 `plugin`。Linux 使用本地 C++17 编译器。TensorRT 还需要 CUDA、TensorRT 10.8 头文件和库。Core ML 使用 macOS 上的 Xcode 工具链。自定义算子按运行环境和实际权重计算，换设备、精度、编译器或宿主配置后需要重新核验。Paddle 和 TensorRT 也可用 `projection.process.isolated_loader` 在独立环境加载。

Core ML 的 Python 加载器支持 `.mlmodel` 文件或 `.mlpackage` 目录。历史自定义层须先在独立进程按受信任的发布包说明注册，部分依赖 libtorch。U-Flow 旧版 Paddle CaiT 算子接收 448 和 224 两个分辨率的图像，宿主按原始协议使用双三次插值并拼接两组数据。

历史自定义算子包使用 `DeploymentBundle(..., extension_policy=...)` 显式绑定受信任的清单摘要、制品、依赖和算子库。Python OpenVINO 算子由宿主从受信任的软件包显式提供。Paddle 插件采用进程级注册，建议每个包使用独立进程。不要根据未知部署包自带的声明自动批准加载原生库。

## AnomalyCLIP 的两种部署路径

从受信任的原生 FP32 包重建 OpenVINO 组件时，使用 518 × 518、批量 1 的作者模型。运行环境中须有 OpenVINO 和 PyTorch。可在单独的导出进程里执行以下代码，保存返回的清单摘要。

```python
from baoiad.deploy.anomalyclip_openvino import export

approved_manifest = export("native", "clip-ir", trusted=True)
```

在新的进程中载入清单摘要。导出和比较时，原生侧和部署侧均使用两个 CPU 线程，并保持同样的图像顺序和预处理。

```python
import torch
from baoiad.deploy.anomalyclip_openvino import policy
from baoiad.deploy.bundle import DeploymentBundle

torch.set_num_threads(2)
candidate = DeploymentBundle(
    "clip-ir", device="cpu", trusted=True,
    extension_policy=policy(approved_manifest),
)
```

IR 包含投影、注意力、前馈层、分数与异常图计算所需的权重。OpenVINO 调度图和残差运算，六种自定义算子在宿主 CPU 上调用 PyTorch 张量运算，后续高斯平滑也在宿主执行。换类别时应使用该类别对应的原生包。不要据此推断 OpenVINO 内置算子独立完成推理。

对保留的 ONNX CUDA 图，调用者需从独立可信的发行记录取得图、清单和两个按顺序注册的库的摘要，使用兼容版本的 CUDA、ONNX Runtime 和本地共享库。示例如下。

```python
from baoiad.deploy.bundle import DeploymentBundle

cuda_policy = {
    "format": "onnx", "device": "cuda:0",
    "manifest": approved_manifest_sha256,
    "graph": "graph/0/graph.onnx", "graph_sha256": approved_graph_sha256,
    "extensions": [(packed_library_path, packed_sha256),
                   (visual_library_path, visual_sha256)],
}
candidate = DeploymentBundle(
    "clip-onnx", device="cuda:0", trusted=True,
    extension_policy=cuda_policy,
)
```

库路径必须是经过核实的宿主绝对路径。此入口禁止 ONNX Runtime 回退到 CPU。原生 CUDA 参照按旧清单分别恢复 cuDNN 和矩阵乘法的 TF32 设置，核验时应记录两个开关的实际取值。不要对未知来源的权重启用 `trusted=True`。

## 用词

逐位一致是一次实际比较的结果。仅使用指定运行模式无法保证它成立。使用输入投影制品时，可报告在该组件与宿主组合下最终预测是否一致。要报告完整编码器或更大的部署范围，需要对应图的真实执行和输出核验记录。

[导出网络组件并核对实际调用](NETWORK_COMPONENTS.md)

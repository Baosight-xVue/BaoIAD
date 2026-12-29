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
- 默认容差判断使用原生值作为相对误差基准，绝对容差为 `1e-6`，相对容差为 `1e-5`。按容差检查时去掉 `--require-bitwise`，可保留 `--field` 要求指定字段存在。新导出包也记录导出时观察到的字段。查看报告里的 `all_within_tolerance`、`all_bitwise`、`rows` 和组件调用记录。
- 原生与部署包须使用相同方法、检查点、检测器和推理配置。每个方法按其公开的预测字段核对。只有图像分数的方法无需构造异常图。
- 每次验证只覆盖这次提供的输入。需要声称整类通过时，另行核对数据集版本、该类别完整测试清单、文件摘要、唯一图像标识和实际顺序。算法需要上下文、分组评分或多轮支持集时，先还原对应协议。重复路径须加 `--allow-repeats` 并为每次访问指定唯一字符串 `input_id`，对照 `count` 和 `unique_inputs`。省略标识时使用解析后的路径。两种部署核验均检查每批图调用，比较两个原生包须单独使用 `--reload-only`。逐位核对的对象是返回字段，无法推断模型内部已经转换的数值精度。

命令行核验会在同一进程分别加载两个实例，检查候选组件的调用。两侧默认使用相同批量，也可显式指定参考批量。命令不会自动重置随机状态。需要独立复现时，在两个进程中分别载入模型并控制种子、批次和设备，再比较逐图输出。

CutPaste 的已拟合检查点新增均值和逆协方差两个缓冲区。旧检查点允许同时缺少二者，单侧缺失会被拒绝。重载后仍须确认存在可用的拟合状态。

常规 TorchScript 加载保留默认模式。对已经验证的图可在推理、验证或计时命令中加 `--torchscript-mode exact`。批量变化时，`baoiad.deploy.bundle.reexport_torchscript` 支持用训练集正常样本同时准备完整批和尾批。每个网络组件按自己实际收到的首维选择执行图。模型本身必须支持这些输入。PatchCore 的 ONNX 编码器及宿主评分见 [专用说明](patchcore_onnx.md)。

批量预测时，建议随每个输出返回访问标识或图像路径。标识能唯一匹配时，BaoIAD 按输入顺序还原结果。两者都没有时，模型须保持批内顺序。分组评分时，每次访问都应返回独立的样本对象。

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

## 如何解读结果

逐位一致是一次实际比较的结果。仅使用指定运行模式无法保证它成立。要报告完整编码器或更大的部署范围，需要对应图的真实执行和输出核验记录。

[导出网络组件并核对实际调用](network_components.md)

## SAA+

将 `model.model_path` 设为可信资产目录。将作者源码放入 `source/`，GroundingDINO 编译扩展放入 `extension/`，GroundingDINO 和 SAM 权重放入 `weights/`，WRN 权重放入 `torch/hub/checkpoints/`。用 `BAOIAD_SAAPLUS_PYTHON` 指定独立解释器，用 `CUDA_VISIBLE_DEVICES` 选择一张兼容 GPU。原环境检查可用 `model.pinned_runtime=True` 启用（Python 3.9.25、CUDA 11.3、sm80）。更换环境后须重建兼容扩展并核验。部署配置在主进程使用 `segment-anything`，通过本地 Unix 套接字执行 `sam.image_encoder`，其余步骤由作者环境执行。只做原生推理时可设 `model.export_encoder=False`。校准输入须产生非常数图，整类常数图和非有限值会报错。`model.dataset` 取 `mvtec` 或 `visa_public`。整类归一化使用该类别全部图像，按顺序输入，每张仅一次。可用 `model.grounding_sha256` 校验权重。

## 模型资产

将可信的作者源码放在 `third_party/`，也可在配置中指定路径。AdaCLIP 默认将 KMeans 随机种子设为 111。复用特定随机序列时，提供 `model.historical_rng` 并选择对应类别。更改状态后需重新核验。

RAD、MH-PatchCore 和 SuperADD 可通过 `model.scope_sha256` 指定资产清单摘要。AnoVL 导出和加载使用相同的 `scope_sha256`。Amazon PatchCore 使用 `model.index_manifest_sha256`。摘要应由独立可信来源提供。替换清单仍需满足算法对文件格式、网络结构和类别的要求。

源码和拟合状态清单的生成方法见[本地资产准备](https://github.com/Baosight-xVue/BaoIAD/blob/v1.2.0/docs/assets.md)。

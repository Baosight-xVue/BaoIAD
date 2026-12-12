# 快速上手

## 运行 CPU 示例

以下命令适用于 Linux 或 macOS 和 Python 3.11。Windows 用户可使用 `py -3.11` 创建环境，再用 `.venv/Scripts/Activate.ps1` 激活。

```bash
git clone --branch osp/baoiad-1.1.0 https://github.com/Baosight-xVue/BaoIAD.git
cd BaoIAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
python examples/ganomaly/quick_demo.py --output-root work_dirs/ganomaly_demo
```

示例会生成权重、原生部署包与 TorchScript 部署包。查看输出的一致性报告后，可以尝试[自定义检测器](../../examples/custom_method/README.md)或[加载预训练权重](user_guides/supersimplenet.md)。

## 交互示例

在 [GANomaly Notebook](../../examples/ganomaly/ganomaly_cpu.ipynb) 中查看每张图的异常分数和热图，调整容差，找出 TorchScript 与原生模型预测差异超出容差的像素。

```bash
python -m pip install -c .github/constraints/ci-cpu.txt jupyterlab matplotlib
python -m jupyterlab examples/ganomaly/ganomaly_cpu.ipynb
```

## 可选依赖

按配置选择[可选依赖](../../pyproject.toml)。例如，`.[flow]` 提供 FrEIA，`.[export-onnx]` 提供 ONNX 支持。

使用依赖 Anomalib 的方法时，建议在独立环境运行 `python -m pip install -e '.[anomalib]'`。本地 VLM-AD 推理需要 `.[local-vlm]`。请另行下载数据集和预训练权重，将 `BAOIAD_ARTIFACT_ROOT` 指向配置中指定的资源根目录。

## 安装验证

```bash
python tools/check_install.py --offline
python tools/check_method_inventory.py
```

这些命令检查本地安装和配置清单。数据、权重和 GPU 运行情况需单独核验。仅加载可信的配置与模型包。

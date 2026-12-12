# CPU 示例

两个示例都会生成测试图像，无需下载数据集或预训练权重。[安装 BaoIAD](get_started.md) 后，在仓库根目录执行命令。

## 训练和导出 GANomaly

```bash
python examples/ganomaly/quick_demo.py
```

[示例脚本](../../examples/ganomaly/README.md) 用四张正常图像训练模型，再加载保存的权重。在 `work_dirs/ganomaly_demo/` 下找到本次运行的目录，打开 `torchscript-parity.json` 核对两张测试图的分数和异常图。可以在 [Notebook](../../examples/ganomaly/ganomaly_cpu.ipynb) 中逐像素查看差异。

## 注册自定义检测器

```bash
PYTHON_BIN=python bash examples/custom_method/run_demo.sh
```

[颜色检测器](../../examples/custom_method/reference_color.py) 为每张图返回异常分数和像素级异常图。脚本调用 `tools/test.py`，检查四张图的输出。要换成自己的检测器，请参考[注册与配置步骤](../../examples/custom_method/README.md)。

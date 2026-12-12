<p align="center">
  <img src="resources/baoiad-hero.png" width="680" alt="BaoIAD">
</p>

[English](README.md) · 简体中文 · [模型库](#模型库) · [快速上手](#cpu-快速上手) · [在线文档](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/zh_cn/) · [更新日志](docs/zh_cn/notes/changelog.md)

[![Documentation](https://readthedocs.org/projects/baoiad/badge/?version=osp-baoiad-1.1.0)](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/zh_cn/)

**BaoIAD** 是基于 PyTorch 和 MMEngine 的工业图像异常检测工具箱。你可以训练检测器或拟合特征库，查看每张图像的异常分数和热图，并逐样本核对导出前后的预测。

![PatchCore、PaDiM 和 SPADE 在瓶子、榛子和瓷砖上的检测结果](resources/vis_examples/anomaly_detection_results.png)

## 模型库

| **自监督合成** | **重建 / ViT** | **判别式方法** |
| --- | --- | --- |
| [GLASS](configs/glass/README.md) (ECCV'2024)<br>[DRAEM](configs/draem/README.md) (ICCV'2021)<br>[DSR](configs/dsr/README.md) (ECCV'2022)<br>[CutPaste](configs/cutpaste/README.md) (CVPR'2021)<br>[NSA](configs/nsa/README.md) (ECCV'2022) | [Dinomaly](configs/dinomaly/README.md) (CVPR'2025)<br>[ViTAD](configs/vitad/README.md) (AAAI'2024)<br>[MemSeg](configs/memseg/README.md) (EAAI'2023)<br>[UniAD](configs/uniad/README.md) (NeurIPS'2022)<br>[GANomaly](configs/ganomaly/README.md) (ACCV'2018)<br>[INP-Former](configs/inpformer/README.md) (CVPR'2025) | [SimpleNet](configs/simplenet/README.md) (CVPR'2023)<br>[SuperSimpleNet](configs/supersimplenet/README.md) (ICPR'2024)<br>[CFA](configs/cfa/README.md) (IEEE Access'2022)<br>[GeneralAD](configs/generalad/README.md) (ECCV'2024) |

| **知识蒸馏** | **混合 / 多模态** | **归一化流** |
| --- | --- | --- |
| [RD++](configs/rdpp/README.md) (CVPR'2023)<br>[AST](configs/ast/README.md) (WACV'2023)<br>[RD](configs/rd/README.md) (CVPR'2022)<br>[EfficientAD](configs/efficientad/README.md) (WACV'2024)<br>[DeSTSeg](configs/destseg/README.md) (CVPR'2023)<br>[L2BT](configs/l2bt/README.md) (IEEE Access'2025)<br>[STFPM](configs/stfpm/README.md) (BMVC'2021) | [UniNet](configs/uninet/README.md) (CVPR'2025)<br>[CFM](configs/cfm/README.md) (CVPR'2024) | [U-Flow](configs/uflow/README.md) (JMIV'2024)<br>[CFlow](configs/cflow/README.md) (WACV'2022)<br>[DifferNet](configs/differnet/README.md) (WACV'2021)<br>[FastFlow](configs/fastflow/README.md) (arXiv'2021)<br>[PyramidFlow](configs/pyramidflow/README.md) (CVPR'2023)<br>[CSFlow](configs/csflow/README.md) (WACV'2022)<br>[PatchFlow](configs/patchflow/README.md) (arXiv'2026) |

| **特征记忆 / 密度估计** | **视觉语言 / 基础模型** | **少样本 / 配准** |
| --- | --- | --- |
| [PatchCore](configs/patchcore/README.md) (CVPR'2022)<br>[PaDiM](configs/padim/README.md) (ICPR'2021)<br>[DFM](configs/dfm/README.md) (ICPR'2021)<br>[DFKDE](configs/dfkde/README.md) (Anomalib / ICIP'2022)<br>[FRE-PCA](configs/fre/README.md) (BMVC'2023)<br>[MH-PatchCore](configs/mhpatchcore/README.md) (arXiv'2026)<br>[RAD](configs/rad/README.md) (ICML'2026)<br>[SuperADD](configs/superadd/README.md) (VAND Challenge'2026) | [MuSc](configs/musc/README.md) (ICLR'2024)<br>[AA-CLIP](configs/aaclip/README.md) (CVPR'2025)<br>[AnoVL](configs/anovl/README.md) (arXiv'2023)<br>[AnomalyCLIP](configs/anomalyclip/README.md) (ICLR'2024)<br>[WinCLIP](configs/winclip/README.md) (CVPR'2023)<br>[AdaCLIP](configs/adaclip/README.md) (ECCV'2024)<br>[SAA+](configs/saaplus/README.md) (arXiv'2023)<br>[AnomalyVFM](configs/anomalyvfm/README.md) (CVPR'2026)<br>[VLM-AD](configs/vlmad/README.md) (Anomalib) | [AnomalyDINO](configs/anomalydino/README.md) (WACV'2025)<br>[RegAD](configs/regad/README.md) (ECCV'2022)<br>[FoundAD](configs/foundad/README.md) (ICLR'2026) |

[查看 51 种方法的命令行名称和默认配置](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/zh_cn/model_zoo.html)

## CPU 快速上手

在 Linux 或 macOS 上使用 Python 3.11。示例自动生成图像，用 GANomaly 完成两次参数更新。

```bash
git clone --branch osp/baoiad-1.1.0 https://github.com/Baosight-xVue/BaoIAD.git
cd BaoIAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
python examples/ganomaly/quick_demo.py --output-root work_dirs/ganomaly_demo
```

打开终端打印的 `torchscript-parity.json`，查看分数和异常图的对比结果。示例还会将一个分数增加 0.1，演示如何发现偏差。

## 查看预测结果

将下面的路径换成示例打印的原生部署包和待测图像，输出目录需使用新路径。仅对刚生成或已核验可信的权重使用 `--trusted-checkpoint`。

```bash
python -m baoiad predict --model /path/to/native-bundle --trusted-checkpoint \
  --source /path/to/image.png --output work_dirs/prediction
```

在 [GANomaly Notebook](examples/ganomaly/ganomaly_cpu.ipynb) 中查看每张图的异常分数和热图，调整容差，找出 TorchScript 与原生模型预测差异超出容差的像素。

## 使用指南

| 任务 | 入口 |
| --- | --- |
| 对比配置 | [MVTec AD 与 VisA](docs/zh_cn/model_zoo.md) |
| 使用自己的图像 | [数据集](docs/zh_cn/dataset_zoo.md) · [训练与评估](docs/zh_cn/user_guides/train_test.md) |
| 加载预训练权重 | [SuperSimpleNet · MVTec AD](docs/zh_cn/user_guides/supersimplenet.md) |
| 添加检测器 | [自定义方法示例](examples/custom_method/README.md) |
| 导出与验证 | [部署指南](docs/zh_cn/user_guides/deployment.md) · [GANomaly](examples/ganomaly/README.md) |

参与开发请阅读[贡献指南](CONTRIBUTING.md)。研究中使用本工具箱时，请按[引用信息](CITATION.cff)标注 BaoIAD，并记录提交号和配置。

© 2026 Baosight-xVue · [Apache-2.0](LICENSE) · [第三方声明](NOTICE)

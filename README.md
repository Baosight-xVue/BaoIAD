<p align="center">
  <img src="resources/baoiad-hero.png" width="680" alt="BaoIAD">
</p>

English · [简体中文](README_zh-CN.md) · [Model Zoo](#model-zoo) · [Quick start](#quick-start-on-cpu) · [Documentation](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/) · [Changelog](docs/en/notes/changelog.md)

[![Documentation](https://readthedocs.org/projects/baoiad/badge/?version=osp-baoiad-1.1.0)](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/)

**BaoIAD** is a PyTorch and MMEngine toolbox for detecting defects in industrial images. Train a detector or fit a memory bank, inspect image scores and anomaly maps, then compare exported predictions with the original model.

![PatchCore, PaDiM and SPADE on Bottle, Hazelnut and Tile](resources/vis_examples/anomaly_detection_results.png)

## Model Zoo

| **Self-supervised synthesis** | **Reconstruction / ViT** | **Discriminative** |
| --- | --- | --- |
| [GLASS](configs/glass/README.md) (ECCV'2024)<br>[DRAEM](configs/draem/README.md) (ICCV'2021)<br>[DSR](configs/dsr/README.md) (ECCV'2022)<br>[CutPaste](configs/cutpaste/README.md) (CVPR'2021)<br>[NSA](configs/nsa/README.md) (ECCV'2022) | [Dinomaly](configs/dinomaly/README.md) (CVPR'2025)<br>[ViTAD](configs/vitad/README.md) (AAAI'2024)<br>[MemSeg](configs/memseg/README.md) (EAAI'2023)<br>[UniAD](configs/uniad/README.md) (NeurIPS'2022)<br>[GANomaly](configs/ganomaly/README.md) (ACCV'2018)<br>[INP-Former](configs/inpformer/README.md) (CVPR'2025) | [SimpleNet](configs/simplenet/README.md) (CVPR'2023)<br>[SuperSimpleNet](configs/supersimplenet/README.md) (ICPR'2024)<br>[CFA](configs/cfa/README.md) (IEEE Access'2022)<br>[GeneralAD](configs/generalad/README.md) (ECCV'2024) |

| **Knowledge distillation** | **Hybrid / multimodal** | **Normalizing flow** |
| --- | --- | --- |
| [RD++](configs/rdpp/README.md) (CVPR'2023)<br>[AST](configs/ast/README.md) (WACV'2023)<br>[RD](configs/rd/README.md) (CVPR'2022)<br>[EfficientAD](configs/efficientad/README.md) (WACV'2024)<br>[DeSTSeg](configs/destseg/README.md) (CVPR'2023)<br>[L2BT](configs/l2bt/README.md) (IEEE Access'2025)<br>[STFPM](configs/stfpm/README.md) (BMVC'2021) | [UniNet](configs/uninet/README.md) (CVPR'2025)<br>[CFM](configs/cfm/README.md) (CVPR'2024) | [U-Flow](configs/uflow/README.md) (JMIV'2024)<br>[CFlow](configs/cflow/README.md) (WACV'2022)<br>[DifferNet](configs/differnet/README.md) (WACV'2021)<br>[FastFlow](configs/fastflow/README.md) (arXiv'2021)<br>[PyramidFlow](configs/pyramidflow/README.md) (CVPR'2023)<br>[CSFlow](configs/csflow/README.md) (WACV'2022)<br>[PatchFlow](configs/patchflow/README.md) (arXiv'2026) |

| **Feature-memory / density** | **Vision-language / foundation** | **Few-shot / registration** |
| --- | --- | --- |
| [PatchCore](configs/patchcore/README.md) (CVPR'2022)<br>[PaDiM](configs/padim/README.md) (ICPR'2021)<br>[DFM](configs/dfm/README.md) (ICPR'2021)<br>[DFKDE](configs/dfkde/README.md) (Anomalib / ICIP'2022)<br>[FRE-PCA](configs/fre/README.md) (BMVC'2023)<br>[MH-PatchCore](configs/mhpatchcore/README.md) (arXiv'2026)<br>[RAD](configs/rad/README.md) (ICML'2026)<br>[SuperADD](configs/superadd/README.md) (VAND Challenge'2026) | [MuSc](configs/musc/README.md) (ICLR'2024)<br>[AA-CLIP](configs/aaclip/README.md) (CVPR'2025)<br>[AnoVL](configs/anovl/README.md) (arXiv'2023)<br>[AnomalyCLIP](configs/anomalyclip/README.md) (ICLR'2024)<br>[WinCLIP](configs/winclip/README.md) (CVPR'2023)<br>[AdaCLIP](configs/adaclip/README.md) (ECCV'2024)<br>[SAA+](configs/saaplus/README.md) (arXiv'2023)<br>[AnomalyVFM](configs/anomalyvfm/README.md) (CVPR'2026)<br>[VLM-AD](configs/vlmad/README.md) (Anomalib) | [AnomalyDINO](configs/anomalydino/README.md) (WACV'2025)<br>[RegAD](configs/regad/README.md) (ECCV'2022)<br>[FoundAD](configs/foundad/README.md) (ICLR'2026) |

[CLI names and default configurations for all 51 methods](https://baoiad.readthedocs.io/en/osp-baoiad-1.1.0/model_zoo.html#benchmark-configurations)

## Quick start on CPU

Use Python 3.11 on Linux or macOS. The demo generates its own images and trains GANomaly for two steps.

```bash
git clone --branch osp/baoiad-1.1.0 https://github.com/Baosight-xVue/BaoIAD.git
cd BaoIAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
python examples/ganomaly/quick_demo.py --output-root work_dirs/ganomaly_demo
```

Open the printed `torchscript-parity.json` to check scores and maps. The demo also changes one score by 0.1 to show how validation catches a mismatch.

## Inspect predictions

Use the native bundle printed by the demo to score an image. Replace both paths and choose a new output directory. Use `--trusted-checkpoint` only for weights you trust, such as the checkpoint you just created.

```bash
python -m baoiad predict --model /path/to/native-bundle --trusted-checkpoint \
  --source /path/to/image.png --output work_dirs/prediction
```

Use the [GANomaly notebook](examples/ganomaly/ganomaly_cpu.ipynb) to plot scores and anomaly maps. Adjust the tolerance to highlight pixels where TorchScript and native predictions differ beyond that limit.

## Guides

| Task | Start here |
| --- | --- |
| Compare configurations | [MVTec AD and VisA](docs/en/model_zoo.md) |
| Use your own images | [Datasets](docs/en/dataset_zoo.md) · [Training and evaluation](docs/en/user_guides/train_test.md) |
| Load pretrained weights | [SuperSimpleNet · MVTec AD](docs/en/user_guides/supersimplenet.md) |
| Add a detector | [Custom method example](examples/custom_method/README.md) |
| Export and validate | [Deployment guide](docs/en/user_guides/deployment.md) · [GANomaly](examples/ganomaly/README.md) |

See the [contribution guide](CONTRIBUTING.md) to submit a change. For research use, cite [BaoIAD](CITATION.cff) and record the commit and configuration.

© 2026 Baosight-xVue · [Apache-2.0](LICENSE) · [Third-party notices](NOTICE)

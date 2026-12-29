# 模型库

BaoIAD 1.2.0 提供 37 种基础方法和 14 种可选适配方法。部署目录涵盖全部 51 种方法，论文评估其中 49 种，未包含 DFM 和 VLM-AD。下表按九个家族列出基础方法，另见[可选适配说明](../adapters.md)。

| **自监督合成** | **重建 / ViT** | **判别式方法** |
| --- | --- | --- |
| [GLASS](../../configs/glass/README.md) (ECCV'2024)<br>[DRAEM](../../configs/draem/README.md) (ICCV'2021)<br>[DSR](../../configs/dsr/README.md) (ECCV'2022)<br>[CutPaste](../../configs/cutpaste/README.md) (CVPR'2021)<br>[NSA](../../configs/nsa/README.md) (ECCV'2022) | [Dinomaly](../../configs/dinomaly/README.md) (CVPR'2025)<br>[ViTAD](../../configs/vitad/README.md) (AAAI'2024)<br>[MemSeg](../../configs/memseg/README.md) (EAAI'2023)<br>[UniAD](../../configs/uniad/README.md) (NeurIPS'2022)<br>[GANomaly](../../configs/ganomaly/README.md) (ACCV'2018) | [SimpleNet](../../configs/simplenet/README.md) (CVPR'2023)<br>[SuperSimpleNet](../../configs/supersimplenet/README.md) (ICPR'2024)<br>[CFA](../../configs/cfa/README.md) (IEEE Access'2022) |

| **知识蒸馏** | **混合 / 统一框架** | **归一化流** |
| --- | --- | --- |
| [RD++](../../configs/rdpp/README.md) (CVPR'2023)<br>[AST](../../configs/ast/README.md) (WACV'2023)<br>[RD](../../configs/rd/README.md) (CVPR'2022)<br>[EfficientAD](../../configs/efficientad/README.md) (WACV'2024)<br>[DeSTSeg](../../configs/destseg/README.md) (CVPR'2023) | [UniNet](../../configs/uninet/README.md) (CVPR'2025) | [U-Flow](../../configs/uflow/README.md) (JMIV'2024)<br>[CFlow](../../configs/cflow/README.md) (WACV'2022)<br>[DifferNet](../../configs/differnet/README.md) (WACV'2021)<br>[FastFlow](../../configs/fastflow/README.md) (arXiv'2021)<br>[PyramidFlow](../../configs/pyramidflow/README.md) (CVPR'2023) |

| **特征记忆 / 密度估计** | **视觉语言 / 基础模型** | **少样本 / 配准** |
| --- | --- | --- |
| [PatchCore](../../configs/patchcore/README.md) (CVPR'2022)<br>[PaDiM](../../configs/padim/README.md) (ICPR'2021)<br>[DFM](../../configs/dfm/README.md) (ICPR'2021)<br>[DFKDE](../../configs/dfkde/README.md) (Anomalib / ICIP'2022) | [MuSc](../../configs/musc/README.md) (ICLR'2024)<br>[AACLIP](../../configs/aaclip/README.md) (CVPR'2025)<br>[AnoVL](../../configs/anovl/README.md) (arXiv'2023)<br>[AnomalyCLIP](../../configs/anomalyclip/README.md) (ICLR'2024)<br>[WinCLIP](../../configs/winclip/README.md) (CVPR'2023)<br>[AdaCLIP](../../configs/adaclip/README.md) (ECCV'2024)<br>[SAA+](../../configs/saaplus/README.md) (arXiv'2023) | [AnomalyDINO](../../configs/anomalydino/README.md) (WACV'2025)<br>[RegAD](../../configs/regad/README.md) (ECCV'2022) |

# Overview

BaoIAD uses MMEngine configurations to connect image preprocessing, model training or fitting, and anomaly scoring. Start with a [method configuration](model_zoo.md), prepare the [dataset](dataset_zoo.md), then [evaluate the detector](user_guides/train_test.md). To move a model to a different runtime, [compare its exported predictions](user_guides/deployment.md) with the native outputs.

Choose a configuration from the [model zoo](model_zoo.md). Check the [installation guide](get_started.md) for optional dependencies and the [deployment guide](user_guides/deployment.md) for export options.

## Architecture Overview

BaoIAD follows the MMEngine paradigm with registries scoped to `baoiad`:

```
baoiad/
├── registry.py          # MODELS, DATASETS, TRANSFORMS, METRICS, HOOKS, ...
├── method_inventory.py  # 51 method entries with config paths and family tags
├── models/
│   └── detectors/       # One module per method (patchcore.py, rd.py, ...)
├── datasets/
│   ├── base_ad_dataset.py
│   ├── mvtec_ad.py      # MVTecADDataset
│   ├── visa.py           # VisADataset
│   └── ...
├── evaluation/
│   └── ad_metric.py # AnomalyDetectionMetric
└── visualization/
    └── ad_visualizer.py  # ADVisualizer, ADVisualizationHook
```

### Core Concepts

- **Registry**: All components (models, datasets, transforms, metrics, hooks) are registered via [`baoiad/registry.py`](../../baoiad/registry.py) using MMEngine's `Registry` with `scope='baoiad'`.
- **Base AD Model**: Many detectors follow a `backbone → neck → head` pattern. The base class handles freezing, forward dispatch (train vs. test), and score aggregation.
- **Data Pipeline**: Dataset configurations select image and mask loading, resizing, normalization and input packing. Some methods (e.g., DRAEM, GLASS) add augmentation transforms.
- **Training Loop**: MMEngine `Runner` drives training. Custom hooks like `MemoryBankHook` handle method-specific logic (e.g., PatchCore memory bank construction).
- **Evaluation**: `AnomalyDetectionMetric` computes image-level metrics (AUROC, F1-max, AP, ECE, FPR@95TPR) and pixel-level metrics (AUROC, F1-max, AP, AUPRO, AUPIMO, ECE).

## Supported Datasets

See [Dataset Zoo](dataset_zoo.md) for the full list of 10 datasets and [Prepare Datasets](user_guides/prepare_dataset.md) for download and setup instructions.

## Quick Start

See [Get Started](get_started.md) for installation and your first training run.

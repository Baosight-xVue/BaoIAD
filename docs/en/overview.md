# Overview

BaoIAD 1.2.0 provides 37 core methods and 14 optional adapters. The deployment catalog covers all 51 methods. The paper evaluates 49, excluding DFM and VLM-AD.

## Workflow

Choose a [configuration](user_guides/config.md) for the method, dataset and training protocol. BaoIAD uses MMEngine to run training or statistical fitting and to restore the inference state. The [deployment guide](user_guides/deployment.md) explains how to compare an exported component and its host-side scoring code with the native model.

### Benchmark Mode

Run `python tools/benchmark.py --protocol author-reference --data_root data/mvtec_ad --methods all --categories all` to train and evaluate any subset of methods across all categories. Results are collected into a unified table with image-level and pixel-level metrics.

### Alignment Evidence

Each core method has a record under [`docs/alignment/`](../alignment/) that records, where available:

- The original paper / code reference used
- Config-level hyperparameter provenance
- Code-path parity checks (forward pass, loss computation, scoring)
- Known implementation differences, runtime prerequisites, and validation limitations

The machine-readable [method-status manifest](../alignment/method_status.json) is the source of truth for whether a record is partially verified or historical evidence. Referenced raw research artifacts are not part of the public release.

### Config System

BaoIAD uses MMEngine's hierarchical config system with `_base_` inheritance. A typical method config is only a `model` definition — everything else (dataset, schedule, runtime) comes from base configs. See [Config System](user_guides/config.md) for details.

## Core method families

| Family | Methods |
|--------|---------|
| Feature-memory / density | PatchCore, PaDiM, DFM, DFKDE |
| Knowledge distillation | RD, RD++, EfficientAD, AST, DeSTSeg |
| Normalizing flow | FastFlow, CFlow, DifferNet, PyramidFlow, U-Flow |
| Reconstruction / ViT | UniAD, Dinomaly, ViTAD, MemSeg, GANomaly |
| Self-supervised synthesis | DRAEM, GLASS, DSR, CutPaste, NSA |
| Discriminative | SimpleNet, SuperSimpleNet, CFA |
| Vision-language / foundation | WinCLIP, AnomalyCLIP, AnoVL, MuSc, SAA+, AdaCLIP, AACLIP |
| Few-shot / registration | RegAD, AnomalyDINO |
| Hybrid / unified | UniNet |

The core benchmark inventory is in [`baoiad/method_inventory.py`](../../baoiad/method_inventory.py).

## Architecture Overview

BaoIAD follows the MMEngine paradigm with registries scoped to `baoiad`:

```
baoiad/
├── registry.py          # MODELS, DATASETS, TRANSFORMS, METRICS, HOOKS, ...
├── method_inventory.py  # 37 method entries with config paths and family tags
├── models/
│   └── detectors/       # One module per method (patchcore.py, rd.py, ...)
├── datasets/
│   ├── base_ad_dataset.py
│   ├── mvtec_ad.py      # MVTecADDataset
│   ├── visa.py           # VisADataset
│   └── ...
├── evaluation/
│   └── anomaly_metric.py # AnomalyDetectionMetric
└── visualization/
    └── ad_visualizer.py  # ADVisualizer, ADVisualizationHook
```

### Core Concepts

- **Registry**: All components (models, datasets, transforms, metrics, hooks) are registered via [`baoiad/registry.py`](../../baoiad/registry.py) using MMEngine's `Registry` with `scope='baoiad'`.
- **Base AD Model**: All detectors follow a `backbone → neck → head` pattern. The base class handles freezing, forward dispatch (train vs. test), and score aggregation.
- **Data Pipeline**: A standard `LoadImage → LoadMask → ResizeAD → NormalizeAD → PackADInputs` pipeline shared across all datasets. Some methods (e.g., DRAEM, GLASS) add augmentation transforms.
- **Training Loop**: MMEngine `Runner` drives training. Custom hooks like `MemoryBankHook` handle method-specific logic (e.g., PatchCore memory bank construction).
- **Evaluation**: `AnomalyDetectionMetric` computes image-level metrics (AUROC, F1-max, AP, ECE, FPR@95TPR) and pixel-level metrics (AUROC, F1-max, AP, AUPRO, AUPIMO, ECE).

## Supported Datasets

See [Dataset Zoo](dataset_zoo.md) for the full list of 10 datasets and [Prepare Datasets](user_guides/prepare_dataset.md) for download and setup instructions.

## Quick Start

See [Get Started](get_started.md) for installation and your first training run.

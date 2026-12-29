# Changelog

## v1.2.0

BaoIAD 1.2.0 provides 37 core methods and 14 optional adapters. The deployment catalog covers all 51 methods. The paper evaluates 49, excluding DFM and VLM-AD. The release includes component export in six formats, the PatchCore ONNX exact mode, custom operator sources and [verification tables](../../../results/README.md).

Optional adapters now register through `baoiad.adapters`. Install `.[adapters]` where needed. Each method has its own configuration directory. Statistical fitting uses `tools/fit.py`. Update saved configuration imports before loading a model. A bundle that records older Python sources may require re-export. Recheck predictions after migration.

MemSeg, AdaCLIP and the official AnomalyCLIP training path now optimize the
total loss once. Component metrics use the suffix `_component`. If continuing
an older run, record the code revision because the training objective has
changed. The published result tables retain their original measurements.

Deployment checks preserve per-image outputs across batches, validate score
and map shapes and use the reference value at full comparison precision for
tolerance checks. PatchCore speed tests now include a working search index.
See the [CutPaste configuration notes](../../../configs/cutpaste/README.md)
before loading a custom projection head.

## v1.1.0 development series


### Compatibility and migration

- Python 3.10 or newer is required; supported CI environments use Python 3.10
  and 3.12.
- The core environment uses `mmcv-lite>=2.0` and does not require compiled MMCV
  operators.
- RegAD's deterministic fallback remains available by default. Set
  `strict_require_official_support_set=True` to require the official support
  set and fail instead of falling back.
- ViTAD exact-order evaluation requires a user-provided, verified
  `--order-file`; BaoIAD does not generate or redistribute that upstream file.
- Checkpoint loading is restricted by default. Use `--trusted-checkpoint` only
  for a verified legacy pickle checkpoint, because loading it may execute code.
- Unsupported public extras from older metadata (`mamba`, `mmpretrain`, and
  `faiss-gpu`) are no longer declared. Use the supported CPU FAISS extra or
  install method-specific dependencies explicitly when following upstream code.
- The legacy `imgaug` extra is no longer declared because packaged paths use
  local SciPy/torchvision augmentation alternatives. Legacy
  callers should migrate to those paths instead of relying on the old extra.

## v1.0.0 — Initial Release

Release of the BaoIAD unified industrial anomaly detection benchmark.

### Highlights

- **37 methods** across 9 families: feature-memory, knowledge distillation, normalizing flow, reconstruction, self-supervised synthesis, discriminative, vision-language, few-shot, and hybrid/unified.
- **10 supported datasets**: MVTec AD, VisA, BTech, MVTec 3D AD, MVTec LOCO, MPDD, MVTec AD 2, Kolektor, VAD, Real-IAD.
- **Unified evaluation pipeline** with image-level metrics (AUROC, F1-max, AP, ECE, FPR@95TPR) and pixel-level metrics (AUROC, F1-max, AP, AUPRO, AUPIMO, ECE).
- **Implementation provenance and reproducibility records** for the 37-method inventory, with method-specific validation states and known limitations.
- **Benchmark runner** (`tools/benchmark.py`) for large-scale evaluation across methods and categories.
- **Speed benchmark** support for inference latency and throughput measurement.
- **MMEngine-based architecture** with scoped registries for models, datasets, transforms, metrics, hooks, and visualizers.

### Included Methods

| Family | Methods |
|--------|---------|
| Feature-memory / density | PatchCore, PaDiM, DFM, DFKDE |
| Knowledge distillation | RD, RD++, AST, EfficientAD, DeSTSeg |
| Normalizing flow | FastFlow, CFlow, DifferNet, U-Flow, PyramidFlow |
| Reconstruction / ViT | Dinomaly, ViTAD, MemSeg, UniAD, GANomaly |
| Self-supervised synthesis | DRAEM, GLASS, DSR, CutPaste, NSA |
| Discriminative | SimpleNet, SuperSimpleNet, CFA |
| Vision-language / foundation | WinCLIP, AnomalyCLIP, MuSc, AACLIP, AnoVL, AdaCLIP, SAA+ |
| Few-shot / registration | AnomalyDINO, RegAD |
| Hybrid / unified | UniNet |

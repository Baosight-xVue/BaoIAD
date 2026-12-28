# Optional Anomalib adapters

Import `baoiad.anomalib14` to register 14 additional detectors. Their configurations live in [configs/anomalib14](../configs/anomalib14). The core benchmark inventory remains independent of this extension.

The numerical dependency is Anomalib 0cc8e6331a2a667fdb286b981d335393dc846383. Bao owns registry construction, MMEngine preprocessing, loss/optimization, statistical fitting loops, prediction data samples, checkpoints and evaluation. Neither Anomalib Engine nor Lightning model objects are instantiated by adapters. The package may transitively import Lightning through upstream modules.

## Install and execution

Install the optional `anomalib14` extra in an independent environment, or use the pinned local source on PYTHONPATH. The tested versions are torch 2.10.0, torchvision 0.25.0, timm 1.0.22 and MMEngine 0.10.7. Weights must be locally cached and hashed before execution. `TIMM_USE_OLD_CACHE=1` permits the original official URL assets in TORCH_HOME; HF_HUB_OFFLINE=1 forbids network fallback during numerical runs.

Trainable configurations under configs/anomalib14 use native MMEngine loss/train_step. Statistical methods use `python tools/fit_anomalib14.py configs/anomalib14/mhpatchcore.py --work-dir work_dirs/mhpatchcore --data-root data/mvtec_ad`. This entrypoint selects Anomalib14FitRunner: ordinary Runner.train requires an optimizer, which is intentionally absent for statistical fitting. The model owns fit_stage and requires every fitting pass before scoring. Mid-pass transient accumulator checkpoints are rejected.

## Convert a CS-Flow 768 checkpoint

Use `tools/convert_csflow_author_checkpoint.py` with the original graph archive,
its receipt SHA-256, the pinned author checkout and the EfficientNet-B5 release
weights. The converter requires trusted loading for the legacy source archive
and verifies the tensor mapping and fixed permutations. Its output contains a
tensor state dictionary and provenance metadata.

Pass the converted file to `tools/test.py` with
`configs/anomalib14/csflow_author_768.py`. Set
`model.author_backbone_weights` to the bound B5 weights and
`test_dataloader.dataset.cls_names` to the checkpoint's category. The converted
file loads through the default safe checkpoint policy.

The original 768 px config reports image AUROC for the category and for each
defect type against that category's normal images. Its localization heatmaps
remain available for inspection.

## Scope and score semantics

- FRE has separate declared alignment variants: the Anomalib tied autoencoder and the paper-shaped full-image PCA fit. Neither variant is DFM's FRE score option; the PCA variant is not an additional method.
- CSFlow means Cross-Scale Flow; RD already exists as ReverseDistillation and is not added.
- MHPatchCore performs PCA, covariance whitening, then memory coreset fitting, with no dummy loss or fake optimization.
- CFM requires paired RGB/organized-XYZ input. The native paired dataset, transforms and preprocessor enforce matching stems, aligned geometry, real floating-point XYZ and batch size 1. Fixture contract checks do not qualify a real-data run; the full 3D archive and pretrained assets require hash verification before use.
- FoundAD formal identity is pooled multi-class few-shot. A single Carpet run checks only one category.
- RAD requires a predetermined shared multi-category normal bank.
- SuperADD is training-free but fit-required; the supervised description in Anomalib image exports is inaccurate.
- VLM-AD is Anomalib's VLM prompting utility, not an independently published method. A local supported backend emits binary judgments and explanations, without continuous anomaly probabilities or pixel maps.

## Verification

Keep the original score direction and normalization. For gradient-based methods, verify that the intended parameters receive gradients and that frozen parameters remain unchanged. For statistical methods, complete every fitting stage before scoring. In both cases compare the outputs before and after checkpoint reload on the same images. Unit tests with synthetic inputs exercise the adapter interface. See [reproduction results](../results/reproduction.csv) for the comparisons made with reference implementations.

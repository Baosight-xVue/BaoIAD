# Optional Anomalib 14 extension

This private integration branch starts at BaoIAD d2cd6b02599ab2286ef4c9888ab43aa54b2cfcf6. Existing37-method inventory/API remain the release baseline. New registrations are opt-in via `import baoiad.anomalib14`. Implemented adapters are not automatically validated methods.

The numerical dependency is Anomalib 0cc8e6331a2a667fdb286b981d335393dc846383. Bao owns registry construction, MMEngine preprocessing, loss/optimization, statistical fitting loops, prediction data samples, checkpoints and evaluation. Neither Anomalib Engine nor Lightning model objects are instantiated by adapters. The package may transitively import Lightning through upstream modules.

## Install and execution

Install the optional `anomalib14` extra in an independent environment, or use the pinned local source on PYTHONPATH. The qualified65 environment uses torch2.10.0, torchvision0.25.0,timm1.0.22,mmengine0.10.7. Weights must be locally cached and hashed before execution. `TIMM_USE_OLD_CACHE=1` permits the original official URL assets in TORCH_HOME; HF_HUB_OFFLINE=1 forbids network fallback during numerical runs.

Trainable configurations under configs/anomalib14 use native MMEngine loss/train_step. Statistical methods use `python tools/fit_anomalib14.py configs/anomalib14/mhpatchcore.py --work-dir /absolute/new/run --data-root /absolute/dataset`. This entrypoint selects Anomalib14FitRunner: ordinary Runner.train requires an optimizer, which is intentionally absent for statistical fitting. The model owns fit_stage and requires every fitting pass before scoring. Mid-pass transient accumulator checkpoints are rejected.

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

- FRE has separate declared alignment variants: the Anomalib tied autoencoder and the paper-shaped full-image PCA fit. Neither variant is DFM's FRE score option; the PCA variant is not an additional method. Its omitted paper choices and claim ceiling are recorded explicitly.
- CSFlow means Cross-Scale Flow; RD already exists as ReverseDistillation and is not added.
- MHPatchCore performs PCA, covariance whitening, then memory coreset fitting, with no dummy loss or fake optimization.
- CFM requires paired RGB/organized-XYZ input. The native paired dataset, transforms and preprocessor enforce matching stems, aligned geometry, real floating-point XYZ and batch size 1. Fixture contract checks do not qualify a real-data run; the full 3D archive and pretrained assets require hash verification before use.
- FoundAD formal identity is pooled multi-class few-shot. A carpet-only witness is diagnostic.
- RAD requires a predetermined shared multi-category normal bank.
- SuperADD is training-free but fit-required; the supervised description in Anomalib image exports is inaccurate.
- VLM-AD is Anomalib's VLM prompting utility, not an independently published method. A local supported backend emits binary judgments and explanations, without continuous anomaly probabilities or pixel maps.

Raw score/map fields retain upstream semantics. No test-dependent score normalization, AUROC sign flip, or best-Test checkpoint selection is permitted. Configs preserve source-specificbudgets and explicitly document variants; they must pass protocol gates before formal launch. Official-source differences and restricted licenses are recorded in the research protocol records. A short witness does not reproduce paper performance.

## Validation

For gradient methods: real input, finite loss, nonzero trainable gradients, one native OptimWrapper step, frozenbackbone invariance, shared-weight/input core alignment, and checkpoint score roundtrip. For fit methods: true fit passes, scoring, source core alignment and checkpoint roundtrip. Toy-core contract tests only verify adapter wiring and do not promote a method to integrated. Receipt-bound65 real-model witnesses decide that status.

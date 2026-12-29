# Optional adapters

Choose a configuration from the [English](en/model_zoo.md) or [Chinese](zh_cn/model_zoo.md) model index. Each method page lists the required weights, data layout and outputs. The 14 adapters run by configuration path. The benchmark option `--methods all` selects only the core methods.

## Installation

From the repository root, install the adapters in a separate environment.

```bash
python -m pip install -e ".[adapters]"
```

For local [VLM-AD](../configs/vlmad/README.md) inference, install `.[adapters,local-vlm]` instead.

BaoIAD uses model components from [Anomalib at 0cc8e633](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image). [Registration](../baoiad/adapters.py) makes the detectors available to MMEngine, which runs training, fitting and evaluation. You do not need to start an Anomalib Engine.

Prepare the [local weights and source files](assets.md) for the configuration you choose. For timm models that use the original release URLs, `TIMM_USE_OLD_CACHE=1` selects the Torch cache under `TORCH_HOME`. Set `HF_HUB_OFFLINE=1` to use only locally cached Hugging Face files.

## Running a configuration

Pass `--work-dir` to each command. The default configurations for STFPM, CS-Flow, FRE (autoencoder), INP-Former, L2BT, GeneralAD, FoundAD, PatchFlow and AnomalyVFM disable validation but inherit an evaluator from the dataset. Add `--cfg-options val_evaluator=None` to `tools/train.py` or `tools/test.py` for these configurations. This leaves the test evaluator in place.

### Training and fitting

[STFPM](../configs/stfpm/README.md) trains a student network. Its reference configuration expects MVTec AD under `data/mvtec_ad` by default.

```bash
python tools/train.py configs/stfpm/stfpm.py --protocol author-reference --work-dir work_dirs/stfpm --cfg-options val_evaluator=None
```

[MH-PatchCore](../configs/mhpatchcore/README.md) fits PCA, estimates the covariance and builds a memory bank in three passes over normal images. Run all three with one command.

```bash
python tools/fit.py configs/mhpatchcore/mhpatchcore.py --work-dir work_dirs/mhpatchcore --data-root data/mvtec_ad
```

The fitting runner saves `work_dirs/mhpatchcore/fitted.pth` and evaluates the test set. To resume a fit, pass a checkpoint saved between passes to `--checkpoint`.

### Evaluation and deployment

Use [tools/test.py](../tools/test.py) for evaluation configurations with a test loader. For example, after caching the [AnomalyVFM weights](../configs/anomalyvfm/README.md), run

```bash
python tools/test.py configs/anomalyvfm/anomalyvfm.py --work-dir work_dirs/anomalyvfm --cfg-options val_evaluator=None
```

For configurations with `FitLoop`, use the evaluation step in `tools/fit.py`.

Configurations ending in `_deploy.py` describe inference with existing weights or fitted state. Check the method page for the category, input resolution and scoring code that go with those weights. The [deployment guide](en/user_guides/deployment.md) explains how to export a component and compare predictions with the native model.

### Convert a CS-Flow 768 checkpoint

Run the [checkpoint converter](../tools/convert_csflow_author_checkpoint.py) with the authors' graph archive, its SHA-256, the matching source checkout, EfficientNet-B5 weights and category. Only pass `--trusted-checkpoint` after verifying the archive's provenance. The converter checks the hashes, tensor mapping and fixed permutations.

Pass the converted file to `tools/test.py` with the [768 px configuration](../configs/csflow/csflow_author_768.py). Set `model.author_backbone_weights` to the same B5 weights and `test_dataloader.dataset.cls_names` to the checkpoint's category. The evaluator reports image AUROC for the category and for each defect type against the category's normal images.

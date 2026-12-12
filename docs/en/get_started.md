# Get started

## Run the CPU example

On Linux or macOS with Python 3.11, run the following commands. On Windows, use `py -3.11` and activate the environment with `.venv/Scripts/Activate.ps1`.

```bash
git clone --branch osp/baoiad-1.1.0 https://github.com/Baosight-xVue/BaoIAD.git
cd BaoIAD
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
python examples/ganomaly/quick_demo.py --output-root work_dirs/ganomaly_demo
```

The demo creates a checkpoint and native and TorchScript bundles. Inspect the printed parity report, then try the [custom detector](../../examples/custom_method/README.md) or [use pretrained weights](user_guides/supersimplenet.md).

## Interactive examples

Use the [GANomaly notebook](../../examples/ganomaly/ganomaly_cpu.ipynb) to plot scores and anomaly maps. Adjust the tolerance to highlight pixels where TorchScript and native predictions differ beyond that limit.

```bash
python -m pip install -c .github/constraints/ci-cpu.txt jupyterlab matplotlib
python -m jupyterlab examples/ganomaly/ganomaly_cpu.ipynb
```

## Optional dependencies

Select the [extras](../../pyproject.toml) your configuration needs. For example, `.[flow]` installs FrEIA and `.[export-onnx]` adds ONNX support.

For methods that import Anomalib, run `python -m pip install -e '.[anomalib]'` in a separate environment. Local VLM-AD inference uses `.[local-vlm]`. Download the datasets and pretrained weights separately. Set `BAOIAD_ARTIFACT_ROOT` to the directory containing the assets listed in the configuration.

## Check the installation

```bash
python tools/check_install.py --offline
python tools/check_method_inventory.py
```

These checks inspect the local installation and configuration inventory. Verify data, weights and GPU behavior separately. Only load trusted configs and model bundles.

## Dataset setup

Set the `BAOIAD_DATA_ROOT` environment variable to point to the directory containing your datasets:

```bash
# Option 1: Source the provided env script (defaults to <repo>/data/)
source tools/env.sh

# Option 2: Set the variable manually
export BAOIAD_DATA_ROOT=/path/to/your/datasets
```

The env script ([`tools/env.sh`](../../tools/env.sh)) configures `HF_HOME` and `TORCH_HOME`, but does not silently disable network access. Add `--offline` to `train.py`, `test.py`, or `benchmark.py` when all required datasets and weights are already available locally. BaoIAD then enables the supported model-hub offline variables and rejects its own download attempts before opening a connection. Existing offline environment variables are also respected.

Place each dataset under `$BAOIAD_DATA_ROOT/<dataset_name>/` (e.g., `data/mvtec_ad/`, `data/visa/`). See [Prepare Datasets](user_guides/prepare_dataset.md) for download links and expected directory layouts.

## Run on MVTec AD

These author configurations use the test set for validation. For independent model selection, supply a separate validation split.

Train PatchCore on MVTec AD (all categories):

```bash
python tools/train.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py --protocol author-reference \
    --work-dir runs/patchcore_mvtec
```

This will:

1. Load the config from [`configs/patchcore/patchcore_wrn50_256_mvtec_strict.py`](../../configs/patchcore/patchcore_wrn50_256_mvtec_strict.py), which inherits base configs for runtime, MVTec AD dataset, and a 100-epoch schedule.
2. Train PatchCore with a WideResNet-50-2 backbone on all 15 MVTec AD categories.
3. Save checkpoints and logs to `runs/patchcore_mvtec/`.

### Test a Checkpoint

After training completes, evaluate the model:

```bash
python tools/test.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py \
    "$(cat runs/patchcore_mvtec/last_checkpoint)" \
    --work-dir runs/patchcore_mvtec
```

### Train a Single Category

Override the dataset category from the command line:

```bash
python tools/train.py configs/patchcore/patchcore_wrn50_256_mvtec_strict.py --protocol author-reference \
    --work-dir runs/patchcore_bottle \
    --cfg-options \
    train_dataloader.dataset.data_root=data/mvtec_ad \
    train_dataloader.dataset.cls_names="['bottle']" \
    train_dataloader.dataset.multi_class=False \
    val_dataloader.dataset.data_root=data/mvtec_ad \
    val_dataloader.dataset.cls_names="['bottle']" \
    val_dataloader.dataset.multi_class=False \
    test_dataloader.dataset.data_root=data/mvtec_ad \
    test_dataloader.dataset.cls_names="['bottle']" \
    test_dataloader.dataset.multi_class=False
```

### Force CPU Mode

Both `train.py` and `test.py` support a `--cpu` flag:

```bash
python tools/train.py <config> --cpu --work-dir runs/cpu_test
```

## Output Directory Structure

After training, the work directory contains:

```
runs/patchcore_mvtec/
├── <timestamp>/
│   ├── vis_data/          # Visualization outputs (when enabled)
│   └── <timestamp>.log    # Training log
├── last_checkpoint        # Path to latest checkpoint (for resume)
└── <epoch>.pth            # Periodic checkpoints
```

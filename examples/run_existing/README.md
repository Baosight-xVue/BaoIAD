# Run an existing BaoIAD method

This example has two separate purposes:

1. run an existing trained BaoIAD algorithm through the repository's real MMEngine test entry point; and
2. exercise the repository's real deployment parity gate on CPU, including a deliberate failure.

It does not define a replacement model, download weights, or train on paper data.

## Zero-input quick start

From the repository root, run:

```bash
python examples/run_existing/quick_demo.py
```

This CPU-only smoke test creates a unique run directory under `work_dirs/run_existing_demo/` and then:

1. generates four normal training images and two test images at 32x32;
2. runs two optimizer updates of the built-in `GanomalyDetector` through `tools/train.py`;
3. reloads the saved `epoch_1.pth` through the standard `tools/test.py` path;
4. exports both a native PyTorch bundle and a real TorchScript CPU graph with `python -m baoiad export`;
5. independently reloads both bundles with `python -m baoiad predict` on the same two demo images;
6. runs `python -m baoiad val` with the native bundle as reference and requires every `pred_*` field to pass at `atol=1e-6, rtol=1e-5`; and
7. adds `0.1` to one saved TorchScript `pred_score` and requires the production `compare_predictions` API to reject that field.

The generated images, one-epoch state, and any reported metrics are demonstration artifacts only. They are not MVTec AD results, paper reproduction evidence, or a trained checkpoint suitable for comparison. The script runs offline and downloads nothing. A successful run prints the unique output directory; its key receipts are `torchscript-parity.json` and `intentional-negative-parity.json`, and the actual serialized graph is `torchscript-bundle/graph/0/graph.torchscript`.

## 1. Evaluate an existing method on CPU

Choose a BaoIAD config, its matching checkpoint, and the top-level dataset directory. For example, a fitted PaDiM checkpoint can be evaluated with:

```bash
python examples/run_existing/run_existing.py \
  --config configs/padim/padim_rn18_256_mvtec_anomalib.py \
  --checkpoint /path/to/padim_bottle.pth \
  --data-root /path/to/datasets \
  --work-dir work_dirs/padim_bottle_cpu
```

The script delegates unchanged to `tools/test.py` and always adds `--cpu --offline`. It sets `BAOIAD_DATA_ROOT` for repository-relative dataset roots. No paper training is repeated. Add MMEngine overrides only when the selected config requires them:

```bash
python examples/run_existing/run_existing.py \
  --config configs/padim/padim_rn18_256_mvtec_anomalib.py \
  --checkpoint /path/to/padim_bottle.pth \
  --data-root /path/to/datasets \
  --cfg-options test_dataloader.batch_size=1
```

Use `--trusted-checkpoint` only for a legacy pickle checkpoint whose source and checksum have already been verified. Use `--dry-run` to validate all paths and inspect the exact delegated command.

## 2. CPU deployment validation

For a real exported native/candidate bundle pair, use BaoIAD's public CLI directly:

```bash
baoiad val \
  --reference /path/to/native-torch-bundle \
  --model /path/to/cpu-target-bundle \
  --source-manifest /path/to/test.json \
  --device cpu \
  --batch-size 1 \
  --atol 1e-6 \
  --rtol 1e-5 \
  --output work_dirs/deployment-parity.json
```

The CLI reloads both bundles, checks method/checkpoint/detector/inference-contract identity, runs predictions, and compares every published `pred_*` field. Exit code `0` means the gate passed; exit code `2` means numerical parity or alarm parity failed.

### Offline positive and intentional-negative smoke

The repository also includes a tiny offline replay so CI can demonstrate the comparator without publishing a model weight or requiring MVTec AD:

```bash
python examples/run_existing/deployment_regression.py \
  --output-dir work_dirs/deployment-regression
```

Expected output:

```text
positive: PASS
intentional negative: PASS (gate rejected pred_score; max_abs=0.1)
```

The fixture is explicitly a minified replay, not a fresh inference result. It contains a real BaoIAD DRAEM CPU-deployment `pred_score` and a 4x4 crop of its anomaly map, with the source artifact SHA-256 recorded in the fixture. The positive arm compares the unchanged values; the negative arm adds `0.1` to `pred_score` and verifies that BaoIAD reports that exact field outside tolerance.

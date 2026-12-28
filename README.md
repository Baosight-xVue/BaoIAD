# BaoIAD 1.2.0 · Industrial anomaly detection

[简体中文](README_zh-CN.md) · [Documentation](docs/en/index.rst) · [Release files](https://github.com/Baosight-xVue/BaoIAD/releases/tag/v1.2.0)

BaoIAD extends MMEngine to accommodate each method’s training schedule, statistical fitting and anomaly scoring. It pairs predictions by image ID to compare them with a reference implementation. After export, component logs and intermediate tensors help locate differences between native and deployed predictions.

## Methods and results

BaoIAD 1.2.0 provides 37 core methods and 14 optional adapters. The deployment catalog covers all 51 methods. The paper evaluates 49, excluding DFM and VLM-AD. The `--methods all` option in `tools/benchmark.py` selects the [core inventory](docs/en/model_zoo.md). See the [adapter guide](docs/anomalib14.md) for the other methods.

- [Reproduction results](results/reproduction.csv) list the settings, comparable metrics and outputs checked for each method. The table distinguishes unverified fields from measured results.
- [Deployment results](results/deployment.csv) cover six formats on every test image in one selected category per method. All 294 combinations meet the specified tolerances. In 225, the checked outputs match bit for bit. See the [field guide](results/README.md) for the exported components, host processing and reuse of outputs.

## Install from the repository root

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c .github/constraints/ci-cpu.txt -e .
```

On Linux, install CPU wheels for `torch` and `torchvision` from `https://download.pytorch.org/whl/cpu` with the same constraints before the last command if needed. On Windows, activate the environment with `.\.venv\Scripts\Activate.ps1`. Obtain datasets and weights from their providers under the applicable licenses.

## Export and verify predictions

- [Component export and host inference](docs/en/user_guides/deployment.md) describes the six formats, required runtimes and the `baoiad` commands.
- [PatchCore ONNX](PATCHCORE_ONNX.md) supports standard export by default. For the Amazon WR50 encoder, `--onnx-mode exact` uses the supplied AuthorConvB1 operator on Linux x86-64 CPU. Retrieval and scoring stay on the host.
- [Per-image checks](DEPLOYMENT_CHECKS.md) compare scores, maps and executed components. [Network components](NETWORK_COMPONENTS.md) describes graph partitioning and custom operators.

For PaddlePaddle conversion with X2Paddle 1.6.0, use ONNX 1.17.0 in a separate environment and set `BAOIAD_PADDLE_CONVERTER_PYTHON` to its Python executable.

## Try GANomaly on the CPU

```bash
python examples/run_existing/quick_demo.py --output-root work_dirs/ganomaly_demo
```

The [demo](examples/run_existing/README.md) creates four training and two test images, runs two updates, reloads the checkpoint and compares the TorchScript and native predictions. It then perturbs one score to check that verification fails.

For a real dataset, use the [SuperSimpleNet ICPR configuration](configs/supersimplenet/README.md) with MVTec AD, cached WRN-50-2 weights and the [authors’ Carpet weights](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing) for [revision 60d1e742](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4).

```bash
export BAOIAD_DATA_ROOT=/path/to/datasets    # contains mvtec_ad/carpet/test
export SSN_CARPET_WEIGHT=/path/to/weights/0/mvtec/carpet/weights.pt
(
set -e
python - "$SSN_CARPET_WEIGHT" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

digest = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
if digest != "d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274":
    raise SystemExit(f"Unexpected Carpet checkpoint SHA-256 {digest}")
PYTHON
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline --work-dir work_dirs/ssn_icpr_carpet \
  --cfg-options "model.release_checkpoint=$SSN_CARPET_WEIGHT"
)
```

The default evaluator computes AU-PRO up to a false positive rate of 0.30. To use the original evaluation protocol, select `supersimplenet_256_mvtec_icpr_release_author.py`. The JIMS variant has separate weights and settings.

## Add a detector

```bash
python examples/custom_method/make_demo_data.py
python tools/test.py examples/custom_method/demo_config.py --cpu --offline --work-dir work_dirs/custom_method_demo
python examples/custom_method/verify_demo.py
```

The [example detector](examples/custom_method/reference_color.py) computes a distance map from a reference color and reports its maximum as the image score. Replace that computation and register the detector in the [config](examples/custom_method/demo_config.py). Inspect `work_dirs/custom_method_demo/predictions/scores.json` for the four sample records.

## More examples

| Task | Command |
|---|---|
| Register a custom detector | `bash examples/custom_method/run_demo.sh` |
| Check saved UniAD predictions | `python examples/uniad/verify_uniad_receipts.py` |
| Detect a deliberate score change | `python examples/run_existing/deployment_regression.py` |
| Locate differences in an AA-CLIP map | `python examples/aa_clip/compare.py` |

Only load trusted configurations, modules and bundles. `--trusted-checkpoint` controls checkpoint deserialization only. See the [license](LICENSE) and [third-party notice](NOTICE.anomalib14).

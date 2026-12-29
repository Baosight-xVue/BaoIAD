## EfficientAD

- **Paper**: [EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies](https://arxiv.org/abs/2303.14535)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Knowledge distillation
- **Backbone**: Patch description network (PDN-S in the MVTec AD configuration)

EfficientAD compares the student's two outputs with a frozen patch description
network and an autoencoder. It averages the two discrepancy maps and takes the
maximum for the image score. The calibrated configuration rescales each map with its
saved quantiles before averaging.

### Configurations

| Config | Description |
|--------|-------------|
| [`efficientad_256_mvtec_strict.py`](efficientad_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`efficientad_256_visa.py`](efficientad_256_visa.py) | VisA |

The [calibrated EfficientAD-S config](efficientad_s_256_mvtec_calibrated.py)
loads the teacher statistics and both pairs of calibration quantiles.
The converter checks that the checkpoint SHA-256 matches the calibration
record before saving the tensors.

```sh
PYTHONPATH="$PWD" python tools/convert_efficientad_calibrated.py \
  iter_70000.pth receipt.json efficientad-calibrated.pth --trusted-checkpoint
python tools/test.py configs/efficientad/efficientad_s_256_mvtec_calibrated.py \
  --offline --cfg-options model.calibrated_checkpoint=efficientad-calibrated.pth \
  test_dataloader.dataset.data_root=/path/to/mvtec_ad
```

Use `--trusted-checkpoint` only for a trusted checkpoint that requires
pickle loading. Set the dataset category to the one in the calibration
record. The converted file contains tensors and uses the saved calibration.

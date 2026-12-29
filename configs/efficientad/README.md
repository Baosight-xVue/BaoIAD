## EfficientAD

> EfficientAD: Accurate Visual Anomaly Detection at Millisecond Level

- **Paper**: [publication](https://arxiv.org/abs/2303.14535)
- **Implementation source**: [upstream repository](https://github.com/open-edge-platform/anomalib); revision: `4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`
- **Category**: Knowledge Distillation
- **Backbone**: PDN + WRN-50-2

EfficientAD combines a lightweight patch description network (PDN) with a student-teacher distillation branch for anomaly detection. The PDN provides fast feature extraction, while the student-teacher branch captures more subtle anomalies through knowledge distillation. During training, the student network learns to match the teacher's output on normal images, and both branches are trained jointly. At inference, anomaly scores combine the PDN's distance to the normal feature distribution and the student-teacher discrepancy, achieving millisecond-level inference.

### Configs

| Config | Description |
|--------|-------------|
| [`efficientad_256_mvtec_strict.py`](efficientad_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`efficientad_256_visa.py`](efficientad_256_visa.py) | VisA |

The [calibrated EfficientAD-S config](efficientad_s_256_mvtec_calibrated.py)
loads the complete 256 px fixed-last local state, including teacher moments
and the two branches' quantiles. The conversion uses the SHA-256 in the
completed run receipt to bind the saved quantiles to their checkpoint.

```sh
PYTHONPATH="$PWD" python tools/convert_efficientad_calibrated.py \
  iter_70000.pth receipt.json efficientad-calibrated.pth --trusted-checkpoint
python tools/test.py configs/efficientad/efficientad_s_256_mvtec_calibrated.py \
  --offline --cfg-options model.calibrated_checkpoint=efficientad-calibrated.pth \
  test_dataloader.dataset.data_root=/path/to/mvtec_ad
```

Use the trusted flag for a verified local legacy checkpoint that needs pickle
loading. The inference config safely reloads the converted tensor-only file
and uses the saved calibration. Set the dataset category to the one in the run
receipt. This configuration follows the fixed local state and Anomalib
inference comparison.

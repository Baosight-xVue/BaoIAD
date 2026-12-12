## RD

> RD: Anomaly Detection via Reverse Distillation

- **Paper**: [publication](https://arxiv.org/abs/2201.10703)
- **Implementation source**: [upstream repository](https://github.com/hq-deng/RD4AD); revision: `6554076872c65f8784f6ece8cfb39ce77e1aee12`
- **Category**: Knowledge Distillation
- **Backbone**: WRN-50-2

RD detects anomalies via reverse distillation — a student network learns to invert the teacher's feature mapping. The key idea is that the student can only learn to invert normal patterns; anomalous features produce large inversion errors because they were never seen during training. During training, the student network is trained to reconstruct the teacher's multi-scale features from normal images using a reverse bottleneck. At inference, the cosine distance between student and teacher features serves as the anomaly score, with both image-level and pixel-level localization.

### Configs

| Config | Description |
|--------|-------------|
| [`rd_author_wrn50_256_mvtec.py`](rd_author_wrn50_256_mvtec.py) | RD4AD evaluation with width-128 OCBE and float64 maps |
| [`rd_wrn50_256_mvtec_strict.py`](rd_wrn50_256_mvtec_strict.py) | Historical BaoIAD width-64 MVTec AD configuration |
| [`rd_wrn50_256_visa.py`](rd_wrn50_256_visa.py) | VisA |

Use the RD4AD evaluation configuration with a matching width-128 BaoIAD
checkpoint containing the teacher, OCBE and decoder tensors. Pass the checkpoint
to `tools/test.py` and set `test_dataloader.dataset.cls_names` to its MVTec AD
category. The historical configuration continues to load width-64 checkpoints.

The RD4AD author config computes image and pixel AUROC from the thresholded
masks and averages PRO over anomaly-labeled images. It uses the author's
per-image 200-threshold sweep and retains three decimal places for all three
metrics.

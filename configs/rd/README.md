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

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.9865±0.0007 | 0.9783±0.0003 | 0.9327±0.0011 | 0.6685±0.0149 | 0.0476±0.0118 | 0.0225±0.0076 |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.9564 | 0.9839 | 0.9239 | 0.4460 | 0.9639 | 0.4104 | 0.8969 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 10.54 | 94.9 | 256 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Knowledge distillation** family. The [implementation provenance and reproducibility record](../../docs/alignment/rd.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **historical evidence**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->

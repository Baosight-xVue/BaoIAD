## SuperSimpleNet

> SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2408.03143)
- **Community implementation**: [Anomalib revision `4f6af1ac`](https://github.com/open-edge-platform/anomalib/tree/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Author inference references**: [ICPR 2024](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4) and [JIMS 2025](https://github.com/blaz-r/SuperSimpleNet/tree/36903ed759e854798f94cc7bbe55e30e2878e4a3)
- **ICPR checkpoint archive**: [author Google Drive file `1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5`](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing), as linked by the fixed ICPR commit
- **Category**: Discriminator
- **Backbone**: WRN-50-2

SuperSimpleNet unifies unsupervised and supervised anomaly detection in a single lightweight architecture. The key innovation is supporting both one-class (unsupervised) and few-shot (supervised) settings through a shared backbone with task-specific heads, enabling flexible deployment. During training, the network is trained on normal images for unsupervised mode, or with both normal and anomalous examples for supervised mode. At inference, the appropriate head produces anomaly scores, with the unsupervised head using feature distance and the supervised head using classification.

### Configs

| Config | Description |
|--------|-------------|
| [`supersimplenet_256_mvtec_strict.py`](supersimplenet_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`supersimplenet_256_mvtec_icpr_release.py`](supersimplenet_256_mvtec_icpr_release.py) | ICPR 2024 checkpoint inference with BaoIAD's common AUPRO@0.30 |
| [`supersimplenet_256_mvtec_icpr_release_author.py`](supersimplenet_256_mvtec_icpr_release_author.py) | ICPR 2024 checkpoint inference with the historical author metric protocol |
| [`supersimplenet_256_mvtec_jims_release.py`](supersimplenet_256_mvtec_jims_release.py) | JIMS 2025 checkpoint inference |
| [`supersimplenet_256_visa.py`](supersimplenet_256_visa.py) | VisA |
| [`supersimplenet_256_visa_jims_release.py`](supersimplenet_256_visa_jims_release.py) | JIMS 2025 VisA checkpoint inference |

For release inference, run `tools/test.py` with the release config and set
`model.release_checkpoint` to the matching author's `weights.pt`. Set
`model.category` and `test_dataloader.dataset.cls_names` to that checkpoint's
category. ICPR uses adapted features for classification. JIMS uses raw features
for classification. Both expose the classifier probability as `pred_score`,
the classifier logit as `pred_score_logit`, and the raw segmentation maximum as
`pred_score_max`. The prediction output includes the raw blurred anomaly map.

With the directory layout specified by the author, the ICPR Carpet example loads `weights/0/mvtec/carpet/weights.pt`. The same file is recorded in the
BaoIAD sealed archive as
`supersimplenet/assets/icpr/run0/mvtec/carpet/weights.pt` (35,442,397 bytes), with SHA-256
`d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274`.
Verify this digest before inference. Do not substitute a checkpoint from the
later JIMS layout: the ICPR and JIMS release configurations use distinct model
states and scoring branches.

The release configs already use BaoIAD's common `AnomalyDetectionMetric` by
default. Its ordinary metric set includes the same generic AUPRO@0.30 used by
other BaoIAD methods and does not import Anomalib's metric classes. To request
only the three common headline metrics explicitly, keep the normal config and
override the metric list:

```bash
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline \
  --cfg-options model.release_checkpoint=/path/to/weights.pt \
  "test_evaluator.metrics=['image_auroc','pixel_auroc','aupro']" \
  test_evaluator.aupro_max_fpr=0.30
```

The historical release comparison is a separate protocol. To reproduce it on
a complete category, use the dedicated author-protocol config in the original
metric environment with `anomalib==0.7.0` and `torchmetrics==0.10.3`:

```bash
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release_author.py \
  --cpu --offline \
  --cfg-options model.release_checkpoint=/path/to/weights.pt
```

`SuperSimpleNetAuthorMetric` normalizes the classifier probability,
segmentation maximum and pixel map independently across the category in
float32. It reports AUROC and AP for both image score branches and the pixel
maps, plus the release's original AUPRO. Use this opt-in path only when checking
the published release protocol. The historical result table retains that
protocol label and must not be presented as the common AUPRO result.

The Carpet command covers 117 test images. On the archived Carpet maps and masks
the common AU-PRO@0.30 is 92.66%. The common AU-PRO is 90.63% and
the historical author-protocol AU-PRO is 91.09% for the same predictions. Both are equal-weight
class averages over all 15 MVTec AD categories and 1,725 test images from that single
published run. The paper's table 3 values are the mean of five runs; the fixed
ICPR README explicitly says the downloadable weights contain only the best
single run, so exact agreement with the paper mean is not expected.

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.9826±0.0010 | 0.9762±0.0004 | 0.9088±0.0013 | 0.6549±0.0142 | 0.1660±0.0029 | 0.2892±0.0040 |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.9443 | 0.9832 | 0.9083 | 0.4023 | 0.9575 | 0.3554 | 0.8748 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 7.18 | 139.2 | 256 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Discriminative** family. The [implementation provenance and reproducibility record](../../docs/alignment/supersimplenet.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **partially verified**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->

## SuperSimpleNet

- **Paper**: [SuperSimpleNet: Unifying Unsupervised and Supervised Learning for Fast and Reliable Surface Defect Detection](https://arxiv.org/abs/2408.03143)
- **Community implementation**: [Anomalib revision `4f6af1ac`](https://github.com/open-edge-platform/anomalib/tree/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Author inference references**: [ICPR 2024](https://github.com/blaz-r/SuperSimpleNet/tree/60d1e742c836bdd5cd24388ffb2250059faa2ec4) and [JIMS 2025](https://github.com/blaz-r/SuperSimpleNet/tree/36903ed759e854798f94cc7bbe55e30e2878e4a3)
- **ICPR checkpoint archive**: [author Google Drive file `1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5`](https://drive.google.com/file/d/1pCfBxCGXdsN0LVuf4R0KIVE6oRXJwMJ5/view?usp=sharing)
- **Category**: Discriminator
- **Backbone**: Wide ResNet-50-2

SuperSimpleNet predicts a segmentation map and an image classification score
in the same forward pass. The local training model and the published checkpoints
use separate inference paths. Choose the configuration that matches your weights.

### Configurations

| Config | Description |
|--------|-------------|
| [`supersimplenet_256_mvtec_strict.py`](supersimplenet_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`supersimplenet_256_mvtec_icpr_release.py`](supersimplenet_256_mvtec_icpr_release.py) | ICPR 2024 checkpoint inference with BaoIAD's common AUPRO@0.30 |
| [`supersimplenet_256_mvtec_icpr_release_author.py`](supersimplenet_256_mvtec_icpr_release_author.py) | ICPR 2024 checkpoint inference with the original ICPR metrics |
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

The ICPR archive stores the carpet checkpoint at
`weights/0/mvtec/carpet/weights.pt` (35,442,397 bytes). Its SHA-256 is
`d22c1516d7143f03756d1cb78dc3d9417e50ed9b5e7dda410ffa62bb3eaa5274`.

The standard release configurations use BaoIAD's `AnomalyDetectionMetric`.
This example requests image AUROC, pixel AUROC and AUPRO at an FPR limit of
0.30.

```bash
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release.py \
  --cpu --offline \
  --cfg-options model.release_checkpoint=/path/to/weights.pt \
  "test_evaluator.metrics=['image_auroc','pixel_auroc','aupro']" \
  test_evaluator.aupro_max_fpr=0.30
```

To reproduce the original ICPR metrics, run the following configuration on
a complete category in an environment with `anomalib==0.7.0` and
`torchmetrics==0.10.3`.

```bash
python tools/test.py configs/supersimplenet/supersimplenet_256_mvtec_icpr_release_author.py \
  --cpu --offline \
  --cfg-options model.release_checkpoint=/path/to/weights.pt
```

`SuperSimpleNetAuthorMetric` normalizes the classifier probability,
segmentation maximum and pixel map independently across the category in
float32. It reports AUROC and AP for both image score branches and the pixel
maps, plus the release's original AUPRO.

## CFA

- **Paper**: [CFA: Coupled-hypersphere-based Feature Adaptation for Target-Oriented Anomaly Localization](https://arxiv.org/abs/2206.04325)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Feature adaptation
- **Backbone**: Wide ResNet-50-2

CFA fits a bank of normal feature centers and trains a descriptor to keep normal
patches close to those centers. The 256 px model weights the nearest distance using
a softmin over neighboring centers and takes the peak of the resulting map as the
image score.

### Configurations

| Config | Description |
|--------|-------------|
| [`cfa_author_224_mvtec.py`](cfa_author_224_mvtec.py) | CFA author WRN50-2 inference with a fitted centroid |
| [`cfa_256_mvtec_strict.py`](cfa_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`cfa_256_visa.py`](cfa_256_visa.py) | VisA |

The 224 configuration uses the author's front-of-block ReLU and class-wide map
normalization. Set `model.category` and `test_dataloader.dataset.cls_names` to
the same category, and `model.task_checkpoint` to a tensor-only archive with
the original `model` and `loss_fn` state dictionaries. The released scoring
protocol uses one process and batches of four. [Pinned CFA author source](https://github.com/sungwool/CFA_for_anomaly_localization/tree/07080868be8dbf7fd5573255bd32c7f7785e7c34)

The author 224 px configuration reports image AUROC, pixel AUROC, and the
author's PRO. It evaluates 200 descending thresholds and rescales both the
false-positive rate and region overlap over points with FPR at or below 0.30.

To extract scoring weights from a native CFA training archive, run
`python tools/convert_cfa_author_checkpoint.py <epoch.pth> <weights.pt>` with
PyTorch 2.6 or later. Set `model.task_checkpoint` to the resulting tensor-only
file and bind the training category. The extracted state contains the encoder,
descriptor, and fitted centroid.

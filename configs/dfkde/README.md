## DFKDE

> Deep Feature Kernel Density Estimation for Anomaly Detection

- **Implementation source**: [upstream repository](https://github.com/open-edge-platform/anomalib); revision: `4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`
- **Category**: Memory Bank
- **Backbone**: ResNet-18 for the pinned Anomalib MVTec configuration

DFKDE fits PCA and a Gaussian kernel density estimator to normal-image embeddings from a frozen backbone. It produces one anomaly score per image. BaoIAD's uniform compatibility map does not provide spatial localization.

### Configs

| Config | Description |
|--------|-------------|
| [`dfkde_256_mvtec_community.py`](dfkde_256_mvtec_community.py) | Anomalib tensor preprocessing and image scoring on MVTec AD |
| [`dfkde_256_mvtec_strict.py`](dfkde_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`dfkde_256_visa.py`](dfkde_256_visa.py) | VisA |

Fit and evaluate one category per run with the community configuration. Set
`train_dataloader.dataset.cls_names` and `test_dataloader.dataset.cls_names` to
the same single category. The fit uses normal training images and disables
validation by default.

New checkpoints save the fitted PCA and KDE tensors and use logging metadata
compatible with the default safe loader. Pass the checkpoint to `tools/test.py`
to reuse the classifier across processes. Older backbone-only checkpoints
require a new fit on the declared normal data.

The default MVTec benchmark uses the pinned Anomalib-style tensor pipeline
and the `resnet18.a1_in1k` backbone. It fits the density model on Train, saves
the final fitted state, then runs image AUROC through the separate evaluation
entry. The historical configuration remains available by explicit path.

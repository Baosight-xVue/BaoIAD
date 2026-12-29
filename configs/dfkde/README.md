## DFKDE (Deep Feature Kernel Density Estimation)

- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Density estimation
- **Backbone**: ResNet-18

DFKDE fits PCA and a Gaussian kernel density estimator to normal-image embeddings
from a frozen backbone. The uniform map repeats the image score at every pixel and
provides no spatial localization.

### Configurations

| Config | Description |
|--------|-------------|
| [`dfkde_256_mvtec_community.py`](dfkde_256_mvtec_community.py) | Anomalib tensor preprocessing and image scoring on MVTec AD |
| [`dfkde_256_mvtec_strict.py`](dfkde_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`dfkde_256_visa.py`](dfkde_256_visa.py) | VisA |

The default MVTec AD benchmark uses `resnet18.a1_in1k` and the Anomalib
preprocessing pipeline. Set `train_dataloader.dataset.cls_names` and
`test_dataloader.dataset.cls_names` to the same single category. Fit on
normal training images, then pass the checkpoint to `tools/test.py` to
evaluate image AUROC. BaoIAD saves both PCA and KDE tensors. A backbone-only
checkpoint requires a new fit.

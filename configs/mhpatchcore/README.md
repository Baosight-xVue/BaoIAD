## MH-PatchCore

- **Paper**: [Mahalanobis PatchCore: Covariance-Aware and Streaming-Compatible Industrial Anomaly Detection](https://arxiv.org/abs/2605.27748)
- **Author implementation**: [NickF93/MH-PatchCore](https://github.com/NickF93/MH-PatchCore/tree/fecde8b1c76463041102d49d999050ffe17a02c6)
- **Adapter**: [Anomalib MH-PatchCore](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/mh_patchcore) · [Setup](../../docs/adapters.md)
- **Backbone**: Wide ResNet-50-2

MH-PatchCore makes three passes over normal images. It fits PCA to patch
features from `layer2` and `layer3`, estimates the covariance of the projected
features, then selects representative patches for a memory bank in the
whitened space. To form the anomaly map, MH-PatchCore upsamples the grid
of squared nearest-neighbor distances and applies a Gaussian filter. The
image score comes from the most anomalous patch, weighted by how well
nearby examples in the bank match it.

### Configurations

| Config | Description |
|--------|-------------|
| [`mhpatchcore.py`](mhpatchcore.py) | Fit on MVTec AD carpet with pretrained `wide_resnet50_2.tv2_in1k` weights and a 224 × 224 center crop. |
| [`mhpatchcore_author_deploy.py`](mhpatchcore_author_deploy.py) | Run the authors' CPU implementation with one shared encoder and a separate FAISS index per category. |

Run `tools/fit.py` once for all three passes. For [deployment](../../docs/assets.md), set
`author_source`, `frozen_scope`, `backbone_checkpoint` and `fitted_root` in
`model`. Each batch must have a single `cls_name` that matches a category
directory under `fitted_root`.

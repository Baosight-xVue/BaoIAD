## FRE

- **Paper**: [FRE: A Fast Method For Anomaly Detection And Segmentation](https://arxiv.org/abs/2211.12650)
- **Author implementation**: [Intel Labs project](https://intellabs.github.io/dfm/) · [FRE source](https://github.com/onatucsd/dfm/tree/8c64c857225a5d29a69db503f62e2dd30d8d9e8b)
- **Adapter**: [Anomalib FRE](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/fre) · [Setup](../../docs/adapters.md)
- **Backbones**: ResNet-50 and EfficientNet-B5

FRE learns to reconstruct a frozen network's features from normal images.
The tied autoencoder and the EfficientNet-B5 model sum squared reconstruction
errors over channels to form a map, then sum that map to score the image.
The ResNet-50 PCA variant instead scores the image by the residual's L2 norm
and averages signed residuals over channels for the map.

### Configurations

| Config | Description |
|--------|-------------|
| [`fre.py`](fre.py) | Train a tied autoencoder with a 220-dimensional bottleneck on pooled ResNet-50 `layer3` features from MVTec AD carpet. |
| [`fre_pca.py`](fre_pca.py) | Fit PCA to one flattened ResNet-50 `layer2` feature tensor per carpet image, retaining 99.5% of the variance. |
| [`fre_author_b5_pca_456_mvtec.py`](fre_author_b5_pca_456_mvtec.py) | Evaluate one MVTec AD category at 456 × 456 with EfficientNet-B5 and a saved 97% PCA basis. |

Use `tools/train.py` for the autoencoder and `tools/fit.py` for
ResNet-50 PCA. For B5 inference, set `model.backbone_weights` and
`model.pca_checkpoint`. Set `model.category` and the test dataset's
`cls_names` to the category used to fit that PCA basis.

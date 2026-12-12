## FRE-PCA

> FRE: A Fast Method for Anomaly Detection and Segmentation

- **Paper**: [BMVC'2023](https://papers.bmvc2023.org/0614.pdf)
- **Implementation source**: [Anomalib · fre](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/fre)
- **Category**: Feature-memory / density

FRE scores an image by the error in reconstructing its features. The default configuration fits PCA on normal images. The tied autoencoder uses a separate training recipe.

### Configs

| Config | Description |
|--------|-------------|
| [`fre.py`](fre.py) | ResNet-50 with a tied linear autoencoder |
| [`fre_author_b5_pca_456_mvtec.py`](fre_author_b5_pca_456_mvtec.py) | EfficientNet-B5 with per-category PCA at 456 px |
| [`fre_pca.py`](fre_pca.py) | Fit PCA on ResNet-50 features |

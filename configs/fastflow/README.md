## FastFlow

- **Paper**: [FastFlow: Unsupervised Anomaly Detection and Localization via 2D Normalizing Flows](https://arxiv.org/abs/2111.07677)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Normalizing flow
- **Backbone**: Wide ResNet-50-2

FastFlow fits a two-dimensional normalizing flow at each feature scale. The detector
upsamples the anomaly maps to the input resolution, averages them across scales and
takes the spatial maximum for the image score.

### Configurations

| Config | Description |
|--------|-------------|
| [`fastflow_wrn50_256_mvtec_strict.py`](fastflow_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`fastflow_wrn50_256_visa.py`](fastflow_wrn50_256_visa.py) | VisA |

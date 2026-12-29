## FastFlow

> FastFlow: Unsupervised Anomaly Detection and Localization via Normalizing Flow

- **Paper**: [publication](https://arxiv.org/abs/2111.07677)
- **Implementation source**: [upstream repository](https://github.com/open-edge-platform/anomalib); revision: `4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`
- **Category**: Normalizing Flow
- **Backbone**: WRN-50-2

FastFlow uses fully convolutional normalizing flows to estimate the likelihood of visual features for anomaly detection. The fully convolutional architecture enables efficient per-position likelihood computation, making both training and inference fast. During training, the flow model learns to map normal features to a standard normal distribution by maximizing log-likelihood. At inference, the negative log-likelihood at each spatial position provides the anomaly map, with image-level scores from the average likelihood.

### Configs

| Config | Description |
|--------|-------------|
| [`fastflow_wrn50_256_mvtec_strict.py`](fastflow_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`fastflow_wrn50_256_visa.py`](fastflow_wrn50_256_visa.py) | VisA |

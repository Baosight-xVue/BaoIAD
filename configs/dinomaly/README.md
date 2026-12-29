## Dinomaly

- **Paper**: [Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection](https://arxiv.org/abs/2405.14325)
- **Implementation source**: [guojiajeremy/Dinomaly](https://github.com/guojiajeremy/Dinomaly) (`c5c76d01a2bd7212f1c4b7dfdad14902d0f48cfe`)
- **Category**: Feature reconstruction
- **Backbone**: DINOv2 ViT-B/14 with registers

Dinomaly-B reconstructs features from a frozen DINOv2 encoder. The MVTec AD
configuration trains one model across all 15 categories on 392 px center crops. The
image score averages the highest 1% of values in the smoothed anomaly map.

### Configurations

| Config | Description |
|--------|-------------|
| [`dinomaly_392_mvtec_strict.py`](dinomaly_392_mvtec_strict.py) | Joint training on 15 MVTec AD categories |
| [`dinomaly_392_visa.py`](dinomaly_392_visa.py) | VisA |
| [`dinomaly_author_release.py`](dinomaly_author_release.py) | Dinomaly-B release inference on MVTec AD or VisA |

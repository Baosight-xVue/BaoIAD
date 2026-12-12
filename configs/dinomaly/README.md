## Dinomaly

> Dinomaly: Less Is More in Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2405.14325)
- **Implementation source**: [upstream repository](https://github.com/guojiajeremy/Dinomaly); revision: `c5c76d01a2bd7212f1c4b7dfdad14902d0f48cfe`
- **Category**: Knowledge Distillation
- **Backbone**: DINOv2-ViT-B/14

Dinomaly uses DINOv2 as a frozen encoder with a lightweight decoder for anomaly detection. The key innovation is using DINOv2's powerful self-supervised features with minimal architectural overhead — only a simple reconstruction decoder is trained. During training, the decoder learns to reconstruct DINOv2 features of normal images. At inference, the reconstruction error in feature space serves as the anomaly score, with both image-level and pixel-level localization.

### Configs

| Config | Description |
|--------|-------------|
| [`dinomaly_392_mvtec_strict.py`](dinomaly_392_mvtec_strict.py) | MVTec AD reference configuration |
| [`dinomaly_392_visa.py`](dinomaly_392_visa.py) | VisA |

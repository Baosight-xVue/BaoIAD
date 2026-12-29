## ViTAD

- **Paper**: [Exploring Plain ViT Reconstruction for Multi-class Unsupervised Anomaly Detection](https://arxiv.org/abs/2312.07495)
- **Implementation source**: [zhangzjn/ADer](https://github.com/zhangzjn/ADer) (`902937a7ed7fa7689674a4ac9b8fe9a72a40c402`)
- **Category**: Feature reconstruction
- **Backbone**: DINO ViT-S/16

ViTAD reconstructs intermediate features from a frozen vision transformer. The
supplied model uses encoder blocks 3, 6 and 9 as reconstruction targets. It compares
the corresponding encoder and decoder features to localize defects.

### Configurations

| Config | Description |
|--------|-------------|
| [`vitad_256_mvtec_strict.py`](vitad_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`vitad_256_visa.py`](vitad_256_visa.py) | VisA |

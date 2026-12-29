## UniAD

- **Paper**: [A Unified Model for Multi-class Anomaly Detection](https://arxiv.org/abs/2206.03687)
- **Training implementation**: [zhangzjn/ADer](https://github.com/zhangzjn/ADer) (`902937a7ed7fa7689674a4ac9b8fe9a72a40c402`)
- **Release implementation**: [zhiyuanyou/UniAD](https://github.com/zhiyuanyou/UniAD/tree/a5b9d9d20c2aae680fa00fe5088616b611e05f3c)
- **Category**: Feature reconstruction
- **Backbone**: EfficientNet-B4

UniAD trains a single transformer to reconstruct features across categories.
Attention masks restrict access to neighboring features, and the reconstruction
error yields the anomaly map. The 256 px configuration uses EfficientNet-B4 despite
the `wrn50` filename. The released model expects 224 px inputs.

### Configurations

| Config | Description |
|--------|-------------|
| [`uniad_wrn50_256_mvtec_strict.py`](uniad_wrn50_256_mvtec_strict.py) | Joint training on MVTec AD at 256 px |
| [`uniad_wrn50_256_visa.py`](uniad_wrn50_256_visa.py) | VisA |
| [`uniad_author_release.py`](uniad_author_release.py) | Inference on 224 px MVTec AD inputs with the published UniAD weights |

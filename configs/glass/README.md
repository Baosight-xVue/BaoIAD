## GLASS

- **Paper**: [A Unified Anomaly Synthesis Strategy with Gradient Ascent for Industrial Anomaly Detection and Localization](https://arxiv.org/abs/2407.09359)
- **Implementation source**: [cqylunlun/GLASS](https://github.com/cqylunlun/GLASS) (`6af03b9d7f7b33a1aebd69cd4c30a41bf020a2d1`)
- **Category**: Synthetic anomaly detection
- **Backbone**: Wide ResNet-50-2

GLASS synthesizes local defects by blending textures into masked image regions. It
also perturbs features and uses gradient ascent to generate hard examples for the
discriminator. The discriminator scores test patches, which form the localization
map.

### Configurations

| Config | Description |
|--------|-------------|
| [`glass_wrn50_288_mvtec_strict.py`](glass_wrn50_288_mvtec_strict.py) | MVTec AD reference configuration |
| [`glass_wrn50_288_visa.py`](glass_wrn50_288_visa.py) | VisA |
| [`glass_author_release.py`](glass_author_release.py) | GLASS-j release inference |

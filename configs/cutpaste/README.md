## CutPaste

- **Paper**: [CutPaste: Self-Supervised Learning for Anomaly Detection and Localization](https://arxiv.org/abs/2104.04015)
- **Implementation source**: [Runinho/pytorch-cutpaste](https://github.com/Runinho/pytorch-cutpaste) (`10d8bf71df76d3a97f0106efee1d76f81d983149`)
- **Category**: Self-supervised learning
- **Backbone**: ResNet-18

The default classifier distinguishes normal images, CutPaste augmentations and
narrow CutPaste-Scar augmentations. Once the Gaussian model is fitted to normal
embeddings, the image score is the Mahalanobis distance to that distribution.
Without a fitted model, the classifier fallback uses one minus the normal-class
probability.

An explicit `proj_dim` sets the final projection width. When loading an older
custom checkpoint, match its trained width or omit `proj_dim` to keep
`head_dims[-1]`. The supplied configuration uses 128 for both.

### Configurations

| Config | Description |
|--------|-------------|
| [`cutpaste_rn18_256_mvtec_strict.py`](cutpaste_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`cutpaste_rn18_256_visa.py`](cutpaste_rn18_256_visa.py) | VisA |

For the [community GDE config](cutpaste_rn18_256_mvtec_community_gde.py), pass
a matching ResNet-18 checkpoint to `tools/test.py`. Set the same category and
dataset root for both loaders. This scorer fits the Gaussian on normal training
images and returns image scores only.

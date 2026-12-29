## CutPaste

> CutPaste: Self-Supervised Learning for Anomaly Detection and Segmentation

- **Paper**: [publication](https://arxiv.org/abs/2104.04015)
- **Implementation source**: [upstream repository](https://github.com/Runinho/pytorch-cutpaste); revision: `10d8bf71df76d3a97f0106efee1d76f81d983149`
- **Category**: Other
- **Backbone**: ResNet-18

CutPaste creates synthetic anomalies by cut-and-paste augmentation of training patches, then trains a binary classifier to distinguish normal from augmented samples. The key idea is that self-supervised classification on synthetic anomalies provides a good proxy for real anomaly detection. During training, patches are either cut out and pasted at random locations (CutPaste) or swapped between images (CutSwap), and a classifier learns to detect these perturbations. At inference, the classifier's anomaly probability serves as the detection score.

### Configs

| Config | Description |
|--------|-------------|
| [`cutpaste_rn18_256_mvtec_strict.py`](cutpaste_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`cutpaste_rn18_256_visa.py`](cutpaste_rn18_256_visa.py) | VisA |

The [community GDE config](cutpaste_rn18_256_mvtec_community_gde.py) evaluates
the image-level scorer from Runinho revision `10d8bf71df76d3a97f0106efee1d76f81d983149`.
Pass a matching BaoIAD ResNet-18 checkpoint to `tools/test.py`. Set the same
category and dataset root for the train and test loaders. The normal training
images supply the Gaussian fit, and the output is an image anomaly score.

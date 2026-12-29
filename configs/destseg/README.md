## DeSTSeg

- **Paper**: [DeSTSeg: Segmentation Guided Denoising Student-Teacher for Anomaly Detection](https://arxiv.org/abs/2211.11317)
- **Implementation source**: [apple/ml-destseg](https://github.com/apple/ml-destseg) (`f6ea31fb5b097698b195f85b1d5e3efaedce9eb6`)
- **Category**: Knowledge distillation and segmentation
- **Backbone**: ResNet-18

DeSTSeg first trains a student to recover clean teacher features from corrupted
images. In the MVTec AD configuration, training switches to the segmentation network
after 1,000 of 5,000 steps. The mean of the 100 highest map values gives the image
score.

### Configurations

| Config | Description |
|--------|-------------|
| [`destseg_rn18_256_mvtec_strict.py`](destseg_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`destseg_rn18_256_visa.py`](destseg_rn18_256_visa.py) | VisA |

## STFPM

- **Paper**: [Student-Teacher Feature Pyramid Matching for Anomaly Detection](https://arxiv.org/abs/2103.04257)
- **Author implementation**: [gdwang08/STFPM](https://github.com/gdwang08/STFPM/tree/2598a5e35fd02f2f9dcfd0f3e8249adc22320e59)
- **Adapter**: [Anomalib STFPM](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/stfpm) · [Setup](../../docs/adapters.md)
- **Backbone**: ResNet-18 for both teacher and student

On normal images, the student learns to match the frozen teacher's features
at `layer1`, `layer2` and `layer3`. At inference, STFPM multiplies the three
maps of feature differences and takes the peak as the image score.

The order of resizing matters. The adapter resizes each map to the input
size before multiplication. The authors' code multiplies the maps at
64 × 64, then resizes the product to 256 × 256 with OpenCV.

### Configurations

| Config | Description |
|--------|-------------|
| [`stfpm.py`](stfpm.py) | Train the student on MVTec AD carpet with an ImageNet teacher (`resnet18.tv_in1k`). |
| [`stfpm_author_release.py`](stfpm_author_release.py) | Run inference with the authors' scoring procedure. Supply a checkpoint containing both teacher and student weights. |

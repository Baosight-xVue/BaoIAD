## SuperADD

> SuperADD: Training-free Class-agnostic Anomaly Segmentation

- **Paper**: [CVPR 2026 VAND 4.0 Challenge report](https://arxiv.org/abs/2605.14808)
- **Original code**: [LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD)
- **Implementation source**: [Anomalib · super_add](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/super_add)
- **Category**: Feature-memory / density

SuperADD extracts features from overlapping patches with a frozen DINOv3 encoder. It fits a memory bank for each feature layer without updating the encoder.

### Configs

| Config | Description |
|--------|-------------|
| [`superadd.py`](superadd.py) | Fit the layer-wise memory banks |
| [`superadd_author_deploy.py`](superadd_author_deploy.py) | Deploy the eight-category MVTec AD 2 state at 640 px |

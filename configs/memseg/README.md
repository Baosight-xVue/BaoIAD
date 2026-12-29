## MemSeg

> MemSeg: A Memory-based Segmentation Method for Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2205.00908)
- **Implementation source**: [upstream repository](https://github.com/TooTouch/MemSeg); revision: `836bd465a9b14422f92666dc29dc36edce2692d0`
- **Category**: Reconstruction
- **Backbone**: ResNet-18

MemSeg uses a memory bank of normal feature descriptors to guide a segmentation network for anomaly detection. The memory bank stores representative normal features, and the segmentation network compares input features against the memory to identify anomalous regions. During training, the memory bank is populated with normal features, and the segmentation network learns to detect discrepancies between input and memory features. At inference, the segmentation network outputs pixel-level anomaly predictions by comparing against the stored normal patterns.

### Configs

| Config | Description |
|--------|-------------|
| [`memseg_rn18_256_mvtec_strict.py`](memseg_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`memseg_rn18_256_visa.py`](memseg_rn18_256_visa.py) | VisA |

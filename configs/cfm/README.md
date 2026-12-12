## CFM

> Multimodal Industrial Anomaly Detection by Crossmodal Feature Mapping

- **Paper**: [CVPR'2024](https://arxiv.org/abs/2312.04521)
- **Original code**: [CVLAB-Unibo/crossmodal-feature-mapping](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping)
- **Implementation source**: [Anomalib · cfm](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/cfm)
- **Category**: RGB+3D multimodal

CFM predicts RGB features from 3D features and vice versa. Use matching RGB and organized XYZ files with identical spatial dimensions and a batch size of one.

### Configs

| Config | Description |
|--------|-------------|
| [`cfm.py`](cfm.py) | RGB-only construction check, disabled for evaluation |
| [`cfm_rgbxyz.py`](cfm_rgbxyz.py) | Paired RGB and XYZ training and evaluation on MVTec 3D-AD |

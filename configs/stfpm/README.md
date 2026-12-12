## STFPM

> Student-Teacher Feature Pyramid Matching for Anomaly Detection

- **Paper**: [BMVC'2021](https://arxiv.org/abs/2103.04257)
- **Implementation source**: [Anomalib · stfpm](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/stfpm)
- **Category**: Knowledge distillation

STFPM trains a student network to match a frozen teacher at multiple feature scales. At inference, discrepancies across scales form the anomaly map.

### Configs

| Config | Description |
|--------|-------------|
| [`stfpm.py`](stfpm.py) | Train a ResNet-18 student |
| [`stfpm_author_release.py`](stfpm_author_release.py) | Inference with released weights |

## GeneralAD

> GeneralAD: Anomaly Detection Across Domains by Attending to Distorted Features

- **Paper**: [ECCV'2024](https://arxiv.org/abs/2407.12427)
- **Original code**: [LucStrater/GeneralAD](https://github.com/LucStrater/GeneralAD)
- **Implementation source**: [Anomalib · general_ad](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/general_ad)
- **Category**: Discriminative

GeneralAD trains a discriminator to identify distorted patch features from a frozen DINOv2 encoder. Its patch scores localize anomalous regions.

### Configs

| Config | Description |
|--------|-------------|
| [`generalad.py`](generalad.py) | Train the discriminator with DINOv2 ViT-L/14 |
| [`generalad_author_deploy.py`](generalad_author_deploy.py) | Inference with the authors’ checkpoint |

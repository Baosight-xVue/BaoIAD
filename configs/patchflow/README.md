## PatchFlow

> PatchFlow: Leveraging a Flow-Based Model with Patch Features

- **Paper**: [arXiv'2026](https://arxiv.org/abs/2602.05238)
- **Original code**: [BOX-LEO/PatchFlow](https://github.com/BOX-LEO/PatchFlow)
- **Implementation source**: [Anomalib · patchflow](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/patchflow)
- **Category**: Normalizing flow

PatchFlow combines features from neighboring patches and models their density with a normalizing flow. The evaluation configs use different sets of test images.

### Configs

| Config | Description |
|--------|-------------|
| [`patchflow.py`](patchflow.py) | Train with EfficientNet-B5 at 768 px |
| [`patchflow_author_768_mvtec.py`](patchflow_author_768_mvtec.py) | Image AUROC over all queries in one category |
| [`patchflow_author_768_mvtec_pixel.py`](patchflow_author_768_mvtec_pixel.py) | Pixel AUROC on anomalous images |
| [`patchflow_author_deploy.py`](patchflow_author_deploy.py) | Shared inference graph for both scoring modes |

## VLM-AD

> Vision-language anomaly classification

- **Implementation source**: [Anomalib · vlm_ad](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/vlm_ad)
- **Category**: Vision-language / foundation

VLM-AD uses a vision-language model to classify an image from a prompt. The local LLaVA backend returns a binary decision and a text explanation. Use accuracy, precision, recall and F1 for evaluation.

### Configs

| Config | Description |
|--------|-------------|
| [`vlmad.py`](vlmad.py) | Local LLaVA 1.6 classification |
| [`vlmad_literal_author_deploy.py`](vlmad_literal_author_deploy.py) | FP32 LLaVA inference with token metadata |

## WinCLIP

- **Paper**: [WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation](https://arxiv.org/abs/2303.14814)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Category**: Vision-language
- **Backbone**: OpenCLIP `ViT-B-16-plus-240`

WinCLIP compares image and window embeddings with text descriptions of normal and
anomalous objects. The default `model.k_shot=0` uses text alone as the reference.
With normal support images, the few-shot path also compares visual features against
those examples.

### Configurations

| Config | Description |
|--------|-------------|
| [`winclip_256_mvtec.py`](winclip_256_mvtec.py) | MVTec AD |
| [`winclip_256_visa.py`](winclip_256_visa.py) | VisA |

The [240px community config](winclip_240_mvtec_community.py) uses the fixed
Anomalib input grid and CLIP tensor normalization from revision
`0cc8e6331a2a667fdb286b981d335393dc846383`. The config defaults to the
OpenCLIP `laion400m_e31` checkpoint. For offline inference, give the local
checkpoint path as `model.backbone.pretrained` in `tools/test.py --cfg-options`.
Install `open_clip_torch==2.24.0` for this configuration.

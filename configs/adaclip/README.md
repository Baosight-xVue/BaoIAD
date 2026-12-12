## AdaCLIP

> AdaCLIP: Adaptive Vision-Language Model for Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2407.15795)
- **Implementation source**: [upstream repository](https://github.com/caoyunkang/AdaCLIP); revision: `b762ac40c3f33c77e7e513e48cb436f059d456da`
- **Category**: Vision-Language
- **Backbone**: OpenCLIP-ViT/L-14

AdaCLIP adaptively adjusts CLIP's visual and textual representations using learnable adapters for anomaly detection. It introduces visual and textual adapter modules that modulate CLIP features based on input content, enabling both zero-shot and few-shot detection. The adapters are trained to enhance the discriminability of CLIP features for anomaly vs. normal patterns, with separate adaptation pathways for image-level classification and pixel-level segmentation. At inference, the adapted CLIP computes anomaly scores by comparing adapted visual features against normal and abnormal text prompts.

### Configs

| Config | Description |
|--------|-------------|
| [`adaclip_author_deploy.py`](adaclip_author_deploy.py) | Cross-dataset inference with image-conditioned prompts |
| [`adaclip_vitl14_336_518_mvtec_strict.py`](adaclip_vitl14_336_518_mvtec_strict.py) | MVTec AD reference configuration |
| [`adaclip_vitl14_336_518_visa.py`](adaclip_vitl14_336_518_visa.py) | VisA |

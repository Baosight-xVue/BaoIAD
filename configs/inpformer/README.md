## INP-Former

> Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection

- **Paper**: [CVPR'2025](https://arxiv.org/abs/2503.02424)
- **Original code**: [luow23/INP-Former](https://github.com/luow23/INP-Former)
- **Implementation source**: [Anomalib · inp_former](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/inp_former)
- **Category**: Reconstruction / ViT

INP-Former extracts normal prototypes from the input image and uses them to guide feature reconstruction. Reconstruction errors locate defects.

### Configs

| Config | Description |
|--------|-------------|
| [`inpformer.py`](inpformer.py) | Train with DINOv2 features and a 392 px crop |
| [`inpformer_author_multiclass_deploy.py`](inpformer_author_multiclass_deploy.py) | Deploy the multiclass checkpoint |

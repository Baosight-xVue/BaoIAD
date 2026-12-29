## AdaCLIP

- **Paper**: [AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection](https://arxiv.org/abs/2407.15795)
- **Implementation source**: [caoyunkang/AdaCLIP](https://github.com/caoyunkang/AdaCLIP) (`b762ac40c3f33c77e7e513e48cb436f059d456da`)
- **Category**: Vision-language
- **Backbone**: CLIP ViT-L/14@336px

AdaCLIP combines shared prompts with prompts generated for each image. The MVTec AD
configuration uses both types in the visual and text encoders. It learns the prompts
from labeled VisA and ClinicDB images and evaluates them on MVTec AD.

### Configurations

| Config | Description |
|--------|-------------|
| [`adaclip_vitl14_336_518_mvtec_strict.py`](adaclip_vitl14_336_518_mvtec_strict.py) | Learn prompts on VisA and ClinicDB, then evaluate on MVTec AD |
| [`adaclip_vitl14_336_518_visa.py`](adaclip_vitl14_336_518_visa.py) | VisA |
| [`adaclip_author_deploy.py`](adaclip_author_deploy.py) | Deployment with the published MVTec AD or VisA weights |

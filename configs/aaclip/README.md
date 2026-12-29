## AA-CLIP

- **Paper**: [AA-CLIP: Enhancing Zero-shot Anomaly Detection via Anomaly-Aware CLIP](https://arxiv.org/abs/2503.06661)
- **Implementation source**: [Mwxinnn/AA-CLIP](https://github.com/Mwxinnn/AA-CLIP) (`53db195f230442aa118c246876c94ba1c76139cc`)
- **Category**: Vision-language
- **Backbone**: CLIP ViT-L/14@336px

AA-CLIP trains separate text and image adapters. For VisA training, set
`model.text_adapter_ckpt` in stage 2 to the matching stage 1 checkpoint. The MVTec
AD evaluation uses the image adapter to score the full image and localize defects
with patch features.

### Configurations

| Config | Description |
|--------|-------------|
| [`aaclip_vitl14_336_256_mvtec.py`](aaclip_vitl14_336_256_mvtec.py) | Compatibility alias for the 518 px MVTec AD configuration |
| [`aaclip_vitl14_336_518_mvtec_strict.py`](aaclip_vitl14_336_518_mvtec_strict.py) | Evaluate the image adapter on MVTec AD at 518 px |
| [`aaclip_vitl14_336_518_visa_32shot_stage1.py`](aaclip_vitl14_336_518_visa_32shot_stage1.py) | VisA, Stage 1, 32-shot |
| [`aaclip_vitl14_336_518_visa_32shot_stage2.py`](aaclip_vitl14_336_518_visa_32shot_stage2.py) | VisA, Stage 2, 32-shot |
| [`aaclip_vitl14_336_518_visa_fullshot_stage1.py`](aaclip_vitl14_336_518_visa_fullshot_stage1.py) | VisA, Stage 1, full-shot |
| [`aaclip_vitl14_336_518_visa_fullshot_stage2.py`](aaclip_vitl14_336_518_visa_fullshot_stage2.py) | VisA, Stage 2, full-shot |
| [`aaclip_author_deploy.py`](aaclip_author_deploy.py) | Deployment with Text5 and either Image15 or Image20 adapter weights |

## AnomalyCLIP

> AnomalyCLIP: Object-Agnostic Prompt Learning for Zero-Shot Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2310.18961)
- **Implementation source**: [upstream repository](https://github.com/zqhang/AnomalyCLIP); revision: `3911738c0867544f545a076ad78f3f11d9ecbfdf`
- **Category**: Vision-Language
- **Backbone**: OpenCLIP-ViT/L-14

AnomalyCLIP learns object-agnostic text prompts that generalize across categories for zero-shot anomaly detection. The core idea is to decouple object-specific semantics from anomaly cues in CLIP's text encoder, learning universal anomaly descriptions that transfer to unseen categories. It uses learnable text prompts with an auxiliary classifier to separate object identity from anomaly information. At inference, the learned prompts are paired with CLIP's visual encoder to compute patch-level anomaly scores without any category-specific training data.

### Configs

| Config | Description |
|--------|-------------|
| [`anomalyclip_author_deploy.py`](anomalyclip_author_deploy.py) | Evaluate the VisA epoch 15 checkpoint on MVTec AD |
| [`anomalyclip_vitl14_336_518_mvtec_strict.py`](anomalyclip_vitl14_336_518_mvtec_strict.py) | MVTec AD reference configuration |
| [`anomalyclip_vitl14_336_518_visa.py`](anomalyclip_vitl14_336_518_visa.py) | VisA |

## AnomalyCLIP

- **Paper**: [AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection](https://arxiv.org/abs/2310.18961)
- **Implementation source**: [zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP) (`3911738c0867544f545a076ad78f3f11d9ecbfdf`)
- **Category**: Vision-language
- **Backbone**: CLIP ViT-L/14@336px

AnomalyCLIP learns object-agnostic prompts for normal and anomalous regions while
keeping CLIP frozen. The MVTec AD configuration trains the prompt learner on the
labeled VisA test split. The VisA configuration reverses the roles of the two
datasets.

### Configurations

| Config | Description |
|--------|-------------|
| [`anomalyclip_vitl14_336_518_mvtec_strict.py`](anomalyclip_vitl14_336_518_mvtec_strict.py) | Learn prompts on VisA and evaluate on MVTec AD |
| [`anomalyclip_vitl14_336_518_visa.py`](anomalyclip_vitl14_336_518_visa.py) | Learn prompts on MVTec AD and evaluate on VisA |
| [`anomalyclip_author_deploy.py`](anomalyclip_author_deploy.py) | Deployment on MVTec AD with the VisA epoch-15 prompt weights |

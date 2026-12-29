## SAA+

- **Paper**: [Segment Any Anomaly without Training via Hybrid Prompt Regularization](https://arxiv.org/abs/2305.10724)
- **Implementation source**: [caoyunkang/Segment-Any-Anomaly](https://github.com/caoyunkang/Segment-Any-Anomaly) (`ff564ed09bef91d86452f62aa1564e778580513e`)
- **Category**: Zero-shot segmentation
- **Backbone**: Grounding DINO, SAM ViT-H and Wide ResNet-50-2

SAA+ uses text prompts to locate candidate regions with Grounding DINO and segments
them with SAM. A separate visual saliency model helps rank the masks. The MVTec AD
configuration takes the maximum anomaly map value as the image score.

### Configurations

| Config | Description |
|--------|-------------|
| [`saaplus_400_mvtec_strict.py`](saaplus_400_mvtec_strict.py) | MVTec AD reference configuration |
| [`saaplus_400_visa.py`](saaplus_400_visa.py) | VisA |
| [`saaplus_author_release_deploy.py`](saaplus_author_release_deploy.py) | Export of the published SAA+ encoder |

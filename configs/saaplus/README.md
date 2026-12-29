## SAA+

> SAA+: Segment Any Anomaly+

- **Paper**: [publication](https://arxiv.org/abs/2305.10724)
- **Implementation source**: [upstream repository](https://github.com/caoyunkang/Segment-Any-Anomaly); revision: `ff564ed09bef91d86452f62aa1564e778580513e`
- **Category**: Other
- **Backbone**: -

SAA+ extends Segment Any Anomaly by combining GroundingDINO and SAM for zero-shot anomaly detection and segmentation. The key idea is leveraging vision-language models to detect anomalies through text prompts (e.g., "defect" or "damage") and then segmenting them using SAM's powerful mask prediction. No training is required — the method uses pre-trained GroundingDINO for anomaly grounding and SAM for mask refinement. At inference, text prompts are used to ground anomalous regions, which are then segmented by SAM for pixel-level anomaly maps.

### Configs

| Config | Description |
|--------|-------------|
| [`saaplus_400_mvtec_strict.py`](saaplus_400_mvtec_strict.py) | MVTec AD reference configuration |
| [`saaplus_400_visa.py`](saaplus_400_visa.py) | VisA |

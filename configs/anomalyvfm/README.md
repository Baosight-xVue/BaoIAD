## AnomalyVFM

> AnomalyVFM -- Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors

- **Paper**: [CVPR'2026](https://arxiv.org/abs/2601.20524)
- **Original code**: [MaticFuc/AnomalyVFM](https://github.com/MaticFuc/AnomalyVFM)
- **Implementation source**: [Anomalib · anomalyvfm](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/anomalyvfm)
- **Category**: Vision foundation / zero-shot

AnomalyVFM transforms features from a pretrained vision model into anomaly scores without fitting on the target category. Supply the pretrained weights before evaluation.

### Configs

| Config | Description |
|--------|-------------|
| [`anomalyvfm.py`](anomalyvfm.py) | Zero-shot evaluation |
| [`anomalyvfm_author_deploy.py`](anomalyvfm_author_deploy.py) | Inference with the authors’ weights |

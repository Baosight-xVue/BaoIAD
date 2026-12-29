## AnomalyVFM

- **Paper**: [AnomalyVFM – Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors](https://arxiv.org/abs/2601.20524)
- **Author implementation**: [MaticFuc/AnomalyVFM](https://github.com/MaticFuc/AnomalyVFM/tree/4da96b493a0b12e4e380fa5bf6573c126342855c)
- **Adapter**: [Anomalib AnomalyVFM](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/anomalyvfm) · [Setup](../../docs/adapters.md)
- **Backbone**: RADIO with DoRA adapters

AnomalyVFM scores an image without training on the target category. One
head predicts the image score from the backbone's global representation.
A separate decoder produces the anomaly map from patch features.

For zero-shot evaluation, cache the [pretrained RADIO model](https://huggingface.co/MaticFuc/anomalyvfm_radio/tree/17654e763c8fae5ae1c44e2ec421a427783d6196)
with its prediction heads. The deployment config also needs local copies
of the AnomalyVFM and RADIO source trees, their manifests and the RADIO
v2.5-L base weights.

### Configurations

| Config | Description |
|--------|-------------|
| [`anomalyvfm.py`](anomalyvfm.py) | Evaluate MVTec AD carpet at 768 × 768. The adapter upsamples the anomaly map to the input size. |
| [`anomalyvfm_author_deploy.py`](anomalyvfm_author_deploy.py) | Run the authors' model on 768 × 768 images and return a 96 × 96 map. |

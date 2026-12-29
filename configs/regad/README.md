## RegAD

- **Paper**: [Registration based Few-Shot Anomaly Detection](https://arxiv.org/abs/2207.07361)
- **Implementation source**: [MediaBrain-SJTU/RegAD](https://github.com/MediaBrain-SJTU/RegAD) (`5e2c1f8c18d302b0354471567846fee3ed2ff063`)
- **Category**: Few-shot registration
- **Backbone**: ResNet-18

RegAD aligns feature maps with spatial transformers. The model augments four
normal support images and fits a Gaussian at each feature location. The peak
of the Mahalanobis distance map gives the image score. Both configurations
use ResNet-18 and 224 px inputs despite the filenames.

### Configurations

| Config | Description |
|--------|-------------|
| [`regad_wrn50_256_mvtec_strict.py`](regad_wrn50_256_mvtec_strict.py) | Four-shot MVTec AD with 224 px inputs |
| [`regad_wrn50_256_visa.py`](regad_wrn50_256_visa.py) | VisA |

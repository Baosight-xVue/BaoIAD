## MemSeg

- **Paper**: [MemSeg: A semi-supervised method for image surface defect detection using differences and commonalities](https://arxiv.org/abs/2205.00908)
- **Implementation source**: [TooTouch/MemSeg](https://github.com/TooTouch/MemSeg) (`836bd465a9b14422f92666dc29dc36edce2692d0`)
- **Category**: Memory-guided segmentation
- **Backbone**: ResNet-18

MemSeg stores normal features in a memory bank and trains a segmentation decoder on
synthetic defects. The decoder compares the input with the stored features at
several scales. The image score averages the 100 highest defect probabilities.

### Configurations

| Config | Description |
|--------|-------------|
| [`memseg_rn18_256_mvtec_strict.py`](memseg_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`memseg_rn18_256_visa.py`](memseg_rn18_256_visa.py) | VisA |
| [`memseg_author_release_deploy.py`](memseg_author_release_deploy.py) | Deployment with category-specific weights and a fitted memory bank |

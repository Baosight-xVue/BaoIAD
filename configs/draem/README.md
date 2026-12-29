## DRAEM

- **Paper**: [DRAEM -- A discriminatively trained reconstruction embedding for surface anomaly detection](https://arxiv.org/abs/2108.07610)
- **Implementation source**: [VitjanZ/DRAEM](https://github.com/VitjanZ/DRAEM) (`2dbf67397ab5c10a1494e5ae70ab59a25d7c35ef`)
- **Category**: Reconstruction
- **Backbone**: Convolutional autoencoder

DRAEM learns to reconstruct clean images from examples with synthetic defects. A
segmentation network sees both the input and its reconstruction and predicts a
defect probability at each pixel. Local averaging followed by a spatial maximum
gives the image score.

### Configurations

| Config | Description |
|--------|-------------|
| [`draem_256_mvtec_strict.py`](draem_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`draem_256_visa.py`](draem_256_visa.py) | VisA |

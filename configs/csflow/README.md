## CS-Flow

- **Paper**: [Fully Convolutional Cross-Scale-Flows for Image-based Defect Detection](https://arxiv.org/abs/2110.02855)
- **Author implementation**: [marco-rudolph/cs-flow](https://github.com/marco-rudolph/cs-flow/tree/88a13b8b3c6eeb1e9bfdcef453adb552fb476cd3)
- **Adapter**: [Anomalib CS-Flow](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/csflow) · [Setup](../../docs/adapters.md)
- **Backbone**: EfficientNet-B5

CS-Flow extracts features at full, half and quarter resolution. Training
keeps the backbone frozen and fits a normalizing flow to all three scales
on normal images. The image score is half the mean squared value of the
flow outputs across all scales.

The default anomaly map multiplies the three upsampled maps. Setting
`anomaly_map_mode="max"` selects the finest map and leaves the image score
unchanged.

### Configurations

| Config | Description |
|--------|-------------|
| [`csflow.py`](csflow.py) | Train at 256 × 256 on MVTec AD carpet with ImageNet weights for EfficientNet-B5. |
| [`csflow_author_largest.py`](csflow_author_largest.py) | Evaluate the finest map at 256 × 256. Set `BAOIAD_CSFLOW_CHECKPOINT` to the trained checkpoint. |
| [`csflow_author_768.py`](csflow_author_768.py) | Evaluate a converted 768 × 768 checkpoint with the authors' channel permutations and score calculation. |

For the 768 × 768 model, [convert the original flow checkpoint](../../docs/adapters.md#convert-a-cs-flow-768-checkpoint)
and set `model.author_backbone_weights` to the matching EfficientNet-B5 weights.

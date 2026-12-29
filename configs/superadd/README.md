## SuperADD

- **Paper**: [SuperADD: Training-free Class-agnostic Anomaly Segmentation – CVPR 2026 VAND 4.0 Workshop Challenge Industrial Track](https://arxiv.org/abs/2605.14808)
- **Author implementation**: [LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD/tree/44cf25144442fbbc1334ea59d1632327a4376d1a) ([CC BY-NC 4.0](https://github.com/LukasRoom/SuperADD/blob/44cf25144442fbbc1334ea59d1632327a4376d1a/LICENSE))
- **Adapter**: [Anomalib SuperADD](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/super_add) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv3 ViT-H+/16

SuperADD splits images into overlapping tiles and collects normal patch
features from four layers of a frozen encoder. It keeps a sample of those
features in a separate bank for each layer. At inference, each patch
retrieves its nearest neighbor from the corresponding bank. The adapter
averages the four layer maps, smooths the result and takes the mean of
the highest 0.1% of pixel scores as the image score.

### Configurations

| Config | Description |
|--------|-------------|
| [`superadd.py`](superadd.py) | Fit on full-resolution MVTec AD carpet images, one at a time, with 448 × 448 tiles. |
| [`superadd_author_deploy.py`](superadd_author_deploy.py) | Use 640 × 640 tiles for the eight public MVTec AD 2 categories. The authors' pipeline returns a continuous anomaly map and a binary mask. |

Cache the encoder weights before running `tools/fit.py`. For deployment,
prepare the SuperADD and DINOv3 sources, the encoder weights and
[all eight sets of banks and settings](../../docs/assets.md).
The input's `cls_name` selects the bank and threshold for that category.

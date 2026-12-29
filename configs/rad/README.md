## RAD

- **Paper**: [Is Task-Specific Training Necessary for Anomaly Detection?](https://arxiv.org/abs/2601.22763)
- **Author implementation**: [longkukuhi/RAD](https://github.com/longkukuhi/RAD/tree/f6b6a1c5408f66d13120192372665657b1247864) ([license](https://github.com/longkukuhi/RAD/blob/f6b6a1c5408f66d13120192372665657b1247864/LICENSE))
- **Adapter**: [Anomalib RAD](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/rad) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv3 ViT-B/16

RAD stores class and patch tokens from normal images in a shared bank.
For each 448 × 448 crop, the final class token retrieves the 150 most similar
images. Each patch then searches a 3 × 3 neighborhood around its position in
those images. RAD combines the dissimilarities from four layers and averages
the highest 1% of the smoothed map to score the image.

### Configurations

| Config | Description |
|--------|-------------|
| [`rad.py`](rad.py) | Build one bank from MVTec AD carpet and grid with `tools/fit.py` and a frozen pretrained encoder. |
| [`rad_author_shared_mvtec.py`](rad_author_shared_mvtec.py) | Evaluate one category against the authors' shared bank of 3,629 normal images from all 15 MVTec AD categories. |
| [`rad_author_shared_deploy.py`](rad_author_shared_deploy.py) | Deploy the same 15-category bank with the matching encoder weights and class order. |

The two author configurations require the RAD source, the encoder weights
used to build the full bank, and the bank's [integrity metadata](../../docs/assets.md).
Selecting a test category only changes which images are evaluated.

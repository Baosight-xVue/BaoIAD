## FoundAD

- **Paper**: [Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors](https://arxiv.org/abs/2510.01934)
- **Author implementation**: [ymxlzgy/FoundAD](https://github.com/ymxlzgy/FoundAD/tree/89ca4dc3709ae517b47eba880a615cb032bcd7aa)
- **Adapter**: [Anomalib FoundAD](https://github.com/open-edge-platform/anomalib/blob/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/foundad/torch_model.py) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv2 ViT-B/14

FoundAD applies CutPaste to normal images and trains a projector to recover
the original patch features. The pretrained encoder stays frozen. At test
time, the mean squared error between each patch feature and its projection
gives the patch score. FoundAD averages the ten largest errors for the image
score and smooths the upsampled error map for localization.

The default support set contains one normal image from `carpet` and one
from `grid`. List both in `artifacts/foundad/support.json`, or set
`BAOIAD_ARTIFACT_ROOT` to change the parent of `foundad/`. Each entry in the
JSON array must contain exactly `category`, `relative_path` (such as
`carpet/train/good/000.png`) and `sha256` (the file's lowercase hex digest).

### Configurations

| Config | Description |
|--------|-------------|
| [`foundad.py`](foundad.py) | Train one projector across both MVTec AD categories at 518 × 518. |

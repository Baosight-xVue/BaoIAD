## CFM

- **Paper**: [Multimodal Industrial Anomaly Detection by Crossmodal Feature Mapping](https://arxiv.org/abs/2312.04521)
- **Author implementation**: [CVLAB-Unibo/crossmodal-feature-mapping](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/tree/63288af858baf773ae56971e6c917b6f62d4afcc) ([license](https://github.com/CVLAB-Unibo/crossmodal-feature-mapping/blob/63288af858baf773ae56971e6c917b6f62d4afcc/LICENSE.txt))
- **Adapter**: [Anomalib CFM](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/cfm) · [Setup](../../docs/adapters.md)
- **Backbones**: DINO ViT-B/8 for RGB and Point-MAE for 3D

Each RGB image needs a matching grid of XYZ coordinates. Pair a PNG in
`rgb/` with a floating-point TIFF of the same stem in `xyz/`. Each coordinate
triple must correspond to the same pixel in the RGB image.

With both encoders frozen, CFM learns to predict RGB features from 3D
features and vice versa on normal pairs. The adapter multiplies the two
error maps, upsamples and smooths the product, then averages the highest
0.1% of pixel values for the image score. The authors' evaluation code
uses a normalized maximum instead.

### Configurations

| Config | Description |
|--------|-------------|
| [`cfm.py`](cfm.py) | Alias for the paired RGB and XYZ configuration. |
| [`cfm_rgbxyz.py`](cfm_rgbxyz.py) | Train and evaluate on MVTec 3D-AD bagel at 224 × 224, one pair per batch. |

Under `BAOIAD_ARTIFACT_ROOT` (default `./artifacts`), place the dataset in
`assets/datasets/mvtec_3d_ad/` and the Point-MAE weights at
`assets/pointmae/pretrain.pth`. Cache `vit_base_patch8_224.dino` for timm.

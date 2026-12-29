## PyramidFlow

> PyramidFlow: High-Resolution Defect Contrastive Localization using Pyramid Normalizing Flow

- **Paper**: [publication](https://arxiv.org/abs/2303.02595)
- **Implementation source**: [upstream repository](https://github.com/gasharper/PyramidFlow)
- **Category**: Normalizing Flow
- **Encoder**: ResNet-18 stem or a semi-invertible 1×1 convolution (FNF)

PyramidFlow learns with a Fourier loss on differences between pairs of normal
images. At inference it compares the query's latent pyramid with a template
averaged over normal training images and combines the differences into a heatmap.

The ResNet-18 strict MVTec config uses the recovered author's category-dependent
pyramid depth and volume normalization through the benchmark entry point. Direct
config use defaults to the bottle category. Both strict MVTec configurations
use 15 epochs at a fixed learning rate of 0.0002. The author procedure scores
MVTec AD Test after each epoch, so the training and benchmark commands require
the explicit `--protocol author-reference` flag with the supplied data split.
They save separate pixel AUROC and full-range PRO winners. PRO is recorded as
`pyramidflow_pro`, and the benchmark uses the complete pixel-selected row.
The run directory records both selections in `pyramidflow_selection.json`.
The result tables below describe the earlier BaoIAD runs.

### Configs

| Config | Description |
|--------|-------------|
| [`pyramidflow_fnf_256_mvtec_strict.py`](pyramidflow_fnf_256_mvtec_strict.py) | MVTec AD reference configuration (FNF backbone) |
| [`pyramidflow_resnet18_1024_mvtec_strict.py`](pyramidflow_resnet18_1024_mvtec_strict.py) | MVTec AD reference configuration |
| [`pyramidflow_resnet18_1024_visa.py`](pyramidflow_resnet18_1024_visa.py) | VisA |

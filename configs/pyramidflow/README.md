## PyramidFlow

- **Paper**: [PyramidFlow: High-Resolution Defect Contrastive Localization using Pyramid Normalizing Flow](https://arxiv.org/abs/2303.02595)
- **Implementation source**: [gasharper/PyramidFlow](https://github.com/gasharper/PyramidFlow)
- **Category**: Normalizing flow
- **Encoder**: ResNet-18 stem or a semi-invertible 1×1 convolution (FNF)

PyramidFlow learns from pairs of normal images using a Fourier loss. To localize a
defect, it compares the query's latent pyramid with a template averaged over normal
training images and combines the differences across levels.

The ResNet-18 benchmark adjusts the pyramid depth and volume normalization
by category. Loading the configuration directly uses the bottle settings.
Both MVTec AD variants train for 15 epochs at a learning rate of 0.0002.

The original protocol scores the test split after each epoch. To run it,
pass `--protocol author-reference`. BaoIAD records separate checkpoint
selections for pixel AUROC and full-range PRO (`pyramidflow_pro`) in
`pyramidflow_selection.json`. The benchmark reports all metrics from the
checkpoint selected by pixel AUROC.

### Configurations

| Config | Description |
|--------|-------------|
| [`pyramidflow_fnf_256_mvtec_strict.py`](pyramidflow_fnf_256_mvtec_strict.py) | MVTec AD reference configuration (FNF backbone) |
| [`pyramidflow_resnet18_1024_mvtec_strict.py`](pyramidflow_resnet18_1024_mvtec_strict.py) | MVTec AD reference configuration |
| [`pyramidflow_resnet18_1024_visa.py`](pyramidflow_resnet18_1024_visa.py) | VisA |
| [`pyramidflow_author_deploy.py`](pyramidflow_author_deploy.py) | Deployment with the FNF encoder and a fitted template |

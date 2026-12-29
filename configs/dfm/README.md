## DFM

- **Paper**: [Probabilistic Modeling of Deep Features for Out-of-Distribution and Adversarial Detection](https://arxiv.org/abs/1909.11786)
- **Implementation source**: [open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib) (`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`)
- **Category**: Density estimation
- **Backbone**: Wide ResNet-50-2

DFM fits a principal subspace to normal image features. The feature reconstruction
error (FRE) measures the squared distance to this subspace. The negative
log-likelihood (NLL) variant instead fits a Gaussian to the projected features.

### Configurations

| Config | Description |
|--------|-------------|
| [`dfm_256_mvtec_strict.py`](dfm_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`dfm_256_mvtec_community_nll.py`](dfm_256_mvtec_community_nll.py) | Anomalib-based MVTec AD image classification with NLL |
| [`dfm_256_visa.py`](dfm_256_visa.py) | VisA |

The [community FRE config](dfm_256_mvtec_community_fre.py) uses the configured
Anomalib WRN-50-2 tv_in1k, layer3, pool4 scorer from revision
`4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a`. Set `model.pca_checkpoint` to
the fitted PCA tensor file for the category, and set the same category in
`test_dataloader.dataset.cls_names`. Run `tools/test.py` with the config.
The file contains `mean`, `singular_vectors`, `singular_values`, and
`num_components`.

The community NLL config uses the PCA and Gaussian recipe from the same
Anomalib revision. Run `tools/train.py` to fit one category's normal training
images, then pass the saved checkpoint to `tools/test.py`. Set the same category
in `train_dataloader.dataset.cls_names` and `test_dataloader.dataset.cls_names`
for their respective commands. This path produces image scores only.

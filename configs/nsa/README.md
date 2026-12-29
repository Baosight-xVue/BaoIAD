## NSA

- **Paper**: [Natural Synthetic Anomalies for Self-Supervised Anomaly Detection and Localization](https://arxiv.org/abs/2109.15222)
- **Implementation source**: [hmsch/natural-synthetic-anomalies](https://github.com/hmsch/natural-synthetic-anomalies) (`919591685307ce030fe27cb77687509dc277189c`)
- **Category**: Self-supervised segmentation
- **Backbone**: ResNet-18 encoder-decoder

NSA blends patches from normal training images into other images and derives pixel
targets from the resulting changes in appearance. The encoder-decoder learns to
predict those changes.

### Configurations

The MVTec AD configuration uses seed 923874273 and starts new workers for
each iterator. It applies binary cross-entropy to the sigmoid output,
draws periodic previews from the training split and evaluates the final
checkpoint. VisA uses a separate loader and validation schedule.

| Config | Description |
|--------|-------------|
| [`nsa_rn18_256_mvtec_strict.py`](nsa_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`nsa_rn18_256_visa.py`](nsa_rn18_256_visa.py) | VisA |

The strict MVTec evaluator uses the author's PRO calculation with eight-connected
regions, whole-category ROC thresholds, and interpolation at FPR 0.30.

To use an author ResNet-18 archive for scoring, run
`python tools/convert_nsa_author_checkpoint.py <author_archive.pt> <bao_checkpoint.pth>`.
The converter accepts the final model state or the intermediate
`model_state_dict` layout. Pass the resulting checkpoint to `tools/test.py`
with the matching category and the strict MVTec config.

The strict MVTec training command uses 560 epochs for hazelnut, metal nut
and screw, and 320 epochs for the other categories. It applies the class
budget to both the training loop and cosine schedule. An explicit
`train_cfg.max_epochs` override shortens the run while preserving the
reference schedule, which can be changed separately with
`param_scheduler.0.T_max`.

## PatchFlow

- **Paper**: [PatchFlow: Leveraging a Flow-Based Model with Patch Features](https://arxiv.org/abs/2602.05238)
- **Author implementation**: [BOX-LEO/PatchFlow](https://github.com/BOX-LEO/PatchFlow/tree/00e9cfe9b68f727dac7101b686cfffd729a0af02)
- **Adapter**: [Anomalib PatchFlow](https://github.com/open-edge-platform/anomalib/blob/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/patchflow/torch_model.py) · [Setup](../../docs/adapters.md)
- **Backbone**: EfficientNet-B5

PatchFlow runs a frozen EfficientNet at three image scales and pools features
over 3 × 3 neighborhoods. A normalizing flow learns to map normal patches to
a standard Gaussian. For a patch with flow output `z`, the adapter computes
`-exp(-mean(z²) / 2)` across channels. The image score is the maximum of
the upsampled map.

For the authors' evaluation configs, set [`model.author_source`](../../docs/assets.md),
`model.backbone_weights` and `model.task_checkpoint`. Match `model.category`
and `test_dataloader.dataset.cls_names` to the checkpoint. Both default to
`bottle`. The pixel evaluation uses only images with defects.

### Configurations

| Config | Description |
|--------|-------------|
| [`patchflow.py`](patchflow.py) | Train on one MVTec AD category at 768 × 768. |
| [`patchflow_author_768_mvtec.py`](patchflow_author_768_mvtec.py) | Compute image AUROC over the full category test set. |
| [`patchflow_author_768_mvtec_pixel.py`](patchflow_author_768_mvtec_pixel.py) | Compute pixel AUROC at the original mask resolution. |
| [`patchflow_author_deploy.py`](patchflow_author_deploy.py) | Deploy both scoring branches with one shared model. |

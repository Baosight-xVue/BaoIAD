## CSFlow

> Fully Convolutional Cross-Scale-Flows for Image-based Defect Detection

- **Paper**: [WACV'2022](https://arxiv.org/abs/2110.02855)
- **Original code**: [marco-rudolph/cs-flow](https://github.com/marco-rudolph/cs-flow)
- **Implementation source**: [Anomalib · csflow](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/csflow)
- **Category**: Normalizing flow

CS-Flow learns the likelihood of normal features at several resolutions. Cross-scale coupling layers exchange information between feature maps.

### Configs

| Config | Description |
|--------|-------------|
| [`csflow.py`](csflow.py) | Train the cross-scale flow |
| [`csflow_author_768.py`](csflow_author_768.py) | Evaluate a converted 768 px checkpoint |
| [`csflow_author_largest.py`](csflow_author_largest.py) | Maximum aggregation across scales with the 256 px checkpoint |

The maximum-map configuration loads `checkpoints/csflow_256.pth` under `BAOIAD_ARTIFACT_ROOT` (default `./artifacts`). Use a 256 px checkpoint.

### Converting a 768 px checkpoint

Run [the converter](../../tools/convert_csflow_author_checkpoint.py) with the original checkpoint, its SHA-256, the pinned author repository and the EfficientNet-B5 weights. Only use `--trusted-checkpoint` for a verified legacy archive. The converter checks the tensor mapping and permutations before saving a state dictionary and source metadata.

Pass the converted checkpoint to `tools/test.py` with [the 768 px config](csflow_author_768.py). Set `model.author_backbone_weights` to the same B5 weights and `test_dataloader.dataset.cls_names` to the checkpoint category. The evaluator reports image AUROC by category and defect type, using normal images from the same category.

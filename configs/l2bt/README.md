## L2BT

- **Paper**: [Learning to Be a Transformer to Pinpoint Anomalies](https://arxiv.org/abs/2407.04092)
- **Author implementation**: [alex-costanzino/L2BT](https://github.com/alex-costanzino/L2BT/tree/13ab1f193f98e897169957b00270bc1566216a92) ([license](https://github.com/alex-costanzino/L2BT/blob/13ab1f193f98e897169957b00270bc1566216a92/LICENSE.txt))
- **Adapter**: [Anomalib L2BT](https://github.com/open-edge-platform/anomalib/blob/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/l2bt/torch_model.py) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv2 ViT-B/14 with four register tokens

The frozen teacher supplies patch features from blocks 7 and 11 (zero-based).
One student predicts block 11 from block 7, and the other learns the reverse
mapping. Both minimize cosine distance on normal images. At inference,
L2BT multiplies the two errors at each patch, upsamples the resulting map
and smooths it. The image score is the mean of the highest 0.1% of pixel
scores.

The MVTec AD training config uses 224 × 224 inputs. The authors' VisA
checkpoints use 1036 × 1036 inputs. For deployment, supply the
[DINOv2 source and manifest](../../docs/assets.md) (`l2bt-dinov2`),
`models/students.py` from the authors' repository and the checkpoint for
the selected category.

### Configurations

| Config | Description |
|--------|-------------|
| [`l2bt.py`](l2bt.py) | Train both students on one MVTec AD category. |
| [`l2bt_author_deploy.py`](l2bt_author_deploy.py) | Deploy a single-category VisA model, defaulting to `candle`. |

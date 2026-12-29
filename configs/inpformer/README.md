## INP-Former

- **Paper**: [Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection](https://arxiv.org/abs/2503.02424)
- **Author implementation**: [luow23/INP-Former](https://github.com/luow23/INP-Former/tree/17d265381d9b323a2ef6e05aab0665a85edebe84)
- **Adapter**: [Anomalib INP-Former](https://github.com/open-edge-platform/anomalib/blob/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/inp_former/torch_model.py) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv2 ViT-B/14 with four register tokens

INP-Former learns to extract normal prototypes from each image. A decoder
uses these prototypes to reconstruct the frozen encoder's features. At test
time, the adapter averages the cosine distances between corresponding feature
maps and smooths the result. The image score is the mean of the highest 1%
of pixel scores.

The training config uses eight prototype tokens. The authors use six by
default. For multiclass deployment, use the authors' six-token checkpoint
and [source files](../../docs/assets.md).

### Configurations

| Config | Description |
|--------|-------------|
| [`inpformer.py`](inpformer.py) | Train on one MVTec AD category. Resize to 448 × 448 and take a 392 × 392 center crop. |
| [`inpformer_author_multiclass_deploy.py`](inpformer_author_multiclass_deploy.py) | Deploy the authors' multiclass model. |

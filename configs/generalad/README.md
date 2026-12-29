## GeneralAD

- **Paper**: [GeneralAD: Anomaly Detection Across Domains by Attending to Distorted Features](https://arxiv.org/abs/2407.12427)
- **Author implementation**: [LucStrater/GeneralAD](https://github.com/LucStrater/GeneralAD/tree/6d1bae22f97318c4fb68e30f0dda523119179600)
- **Adapter**: [Anomalib GeneralAD](https://github.com/open-edge-platform/anomalib/blob/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/general_ad/torch_model.py) · [Setup](../../docs/adapters.md)
- **Backbone**: DINOv2 ViT-L/14

GeneralAD trains a discriminator on patch features from the frozen encoder's
last layer. With `fake_feature_type="random"`, the adapter adds Gaussian noise
to all patches in one copy and to a random subset in another. The discriminator
sees both copies and the original features and learns which patches changed.

The adapter averages the ten highest patch scores to score the image and
upsamples the full patch grid to form the anomaly map.

For deployment, point `model.author_network_source` to the authors'
`src/general_ad.py`. Set `model.class_name` and `model.arm` to match the
checkpoint.

### Configurations

| Config | Description |
|--------|-------------|
| [`generalad.py`](generalad.py) | Train on one MVTec AD category at 518 × 518. |
| [`generalad_author_deploy.py`](generalad_author_deploy.py) | Deploy the authors' model. Defaults to `toothbrush`, arm `I`. |

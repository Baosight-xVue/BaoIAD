## SimpleNet

- **Paper**: [SimpleNet: A Simple Network for Image Anomaly Detection and Localization](https://arxiv.org/abs/2303.15140)
- **Implementation source**: [DonaldRR/SimpleNet](https://github.com/DonaldRR/SimpleNet) (`351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b`)
- **Category**: Discriminator
- **Backbone**: Wide ResNet-50-2

SimpleNet adapts patch features from a frozen backbone and adds Gaussian noise to
create negative examples for a discriminator. For a test image, the discriminator
scores the unperturbed patch features.

### Configurations

| Config | Description |
|--------|-------------|
| [`simplenet_wrn50_288_mvtec_strict.py`](simplenet_wrn50_288_mvtec_strict.py) | MVTec AD reference configuration |
| [`simplenet_wrn50_288_visa.py`](simplenet_wrn50_288_visa.py) | VisA |

The MVTec AD training loop evaluates the model every four epochs. It selects
the checkpoint with the highest image AUROC and uses pixel AUROC to break
ties. All reported metrics come from that checkpoint.

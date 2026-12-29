## RD (RD4AD)

- **Paper**: [Anomaly Detection via Reverse Distillation from One-Class Embedding](https://arxiv.org/abs/2201.10703)
- **Implementation source**: [hq-deng/RD4AD](https://github.com/hq-deng/RD4AD) (`6554076872c65f8784f6ece8cfb39ce77e1aee12`)
- **Category**: Knowledge distillation
- **Backbone**: Wide ResNet-50-2

RD4AD compresses the frozen teacher's feature maps into a one-class embedding. A
decoder reconstructs the features at several scales. Summing the spatial cosine
distances between the teacher and decoder gives the anomaly map.

### Configurations

| Config | Description |
|--------|-------------|
| [`rd_author_wrn50_256_mvtec.py`](rd_author_wrn50_256_mvtec.py) | RD4AD evaluation with width-128 OCBE and float64 maps |
| [`rd_wrn50_256_mvtec_strict.py`](rd_wrn50_256_mvtec_strict.py) | Width-64 OCBE for MVTec AD training and evaluation |
| [`rd_wrn50_256_visa.py`](rd_wrn50_256_visa.py) | VisA |

Choose the configuration that matches the checkpoint's bottleneck width.
For RD4AD evaluation, pass a width-128 checkpoint containing the teacher,
one-class bottleneck embedding (OCBE) and decoder tensors to `tools/test.py`.
Set `test_dataloader.dataset.cls_names` to the checkpoint's MVTec AD category.

The RD4AD author config computes image and pixel AUROC from the thresholded
masks and averages PRO over anomaly-labeled images. It uses the author's
per-image 200-threshold sweep and retains three decimal places for all three
metrics.

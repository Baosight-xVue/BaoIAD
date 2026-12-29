## GANomaly

- **Paper**: [GANomaly: Semi-Supervised Anomaly Detection via Adversarial Training](https://arxiv.org/abs/1805.06725)
- **Implementation source**: [samet-akcay/ganomaly](https://github.com/samet-akcay/ganomaly) (`78da4ea9a99f5b02ab60dd651a18def929176d77`)
- **Category**: Reconstruction
- **Backbone**: Encoder-decoder-encoder generator

GANomaly encodes an image, reconstructs it and encodes the reconstruction. The mean
squared difference between the two latent codes gives the raw image score. BaoIAD
returns a zero map for interface compatibility, so this model supports image-level
evaluation only.

### Configurations

The MVTec AD configuration uses the original folder preprocessing and float32
min–max normalization across the category. A constant set of scores has no
defined normalized value. The generator uses the first scoring batch for
its periodic preview. Training saves a checkpoint only when image AUROC
exceeds the previous best, initially zero.

| Config | Description |
|--------|-------------|
| [`ganomaly_256_mvtec_strict.py`](ganomaly_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`ganomaly_256_visa.py`](ganomaly_256_visa.py) | VisA |

The strict MVTec adapter uses the author's explicit `manualseed` branch
with BaoIAD seed 42 by default. Each worker resets NumPy to this seed and
retains its PyTorch-provided Python and Torch states. The adapter enables
cuDNN's deterministic flag for the run. The original launcher defaults to
`manualseed=-1`, which leaves the process RNGs unseeded by the launcher.

For a pair of native author archives at 256 px, run
`python tools/convert_ganomaly_author_checkpoint.py <weights_dir> <bao_checkpoint>`.
The directory contains `netG.pth` and `netD.pth` from the same author epoch.
Load the resulting checkpoint with `tools/test.py` and
`ganomaly_256_mvtec_strict.py` for the matching category. The checkpoint carries
the two input hashes and the source epoch. The native format stores model
weights and the epoch, so the result supports evaluation and weight
initialization.

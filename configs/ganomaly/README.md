## GANomaly

> GANomaly: Semi-Supervised Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/1805.06725)
- **Implementation source**: [upstream repository](https://github.com/samet-akcay/ganomaly); revision: `78da4ea9a99f5b02ab60dd651a18def929176d77`
- **Category**: Reconstruction
- **Backbone**: GAN

GANomaly uses an encoder-decoder-encoder GAN architecture for anomaly detection. The first encoder compresses the input, the decoder reconstructs it, and the second encoder re-encodes the reconstruction — the anomaly score comes from the latent distance between the two encoders' outputs. During training, the network is trained on normal images with reconstruction and latent consistency losses. At inference, the L2 distance between the two latent representations serves as the anomaly score, as anomalous inputs produce inconsistent latent codes.

### Configs

The strict MVTec configuration uses the released folder preprocessing and
float32 cohort min-max scoring. As in the release, an exactly constant
cohort has no defined normalized score. The MVTec use is a dataset adaptation
of the author program. Training reproduces the extra generator forward for the
author's periodic preview. After epoch scoring, the fixed preview input is the
first scoring batch. BaoIAD performs the forward in memory. The best-AUROC
checkpoint follows the release's strictly greater comparison, starting at zero.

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

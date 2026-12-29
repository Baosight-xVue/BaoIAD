## CFLOW-AD

- **Paper**: [CFLOW-AD: Real-Time Unsupervised Anomaly Detection with Localization via Conditional Normalizing Flows](https://arxiv.org/abs/2107.12571)
- **Implementation source**: [gudovskiy/cflow-ad](https://github.com/gudovskiy/cflow-ad) (`b2ebf9e673a0aa46992a3b18367ec066a57bba89`)
- **Category**: Normalizing flow
- **Backbone**: Wide ResNet-50-2

CFLOW-AD fits a separate conditional flow at each feature scale. The detector
combines the spatial likelihoods into one anomaly map and uses its maximum as the
image score. The set of images used for normalization affects both outputs.

### Configurations

For MVTec AD, run validation and testing on one process so each layer's
likelihoods are normalized over the full category. Direct `predict` calls
and the VisA configuration normalize within each batch. Set
`model.cohort_normalization=False` to use that behavior on MVTec AD.

The MVTec AD pipeline resizes images with Lanczos interpolation and masks
with nearest-neighbor interpolation. It uses reflection padding in the
encoder and FrEIA's soft permutations in the decoders. Each sub-epoch
starts new workers, samples the fiber order from the CPU random stream
and drops the final incomplete training batch.

Every nonzero mask pixel counts as anomalous. AUPRO uses 1,000 descending
thresholds, filled eight-connected components and the FPR range up to 0.30.
The checkpoint hook selects by pixel AUROC. The benchmark tracks the best
value of each metric separately.

| Config | Description |
|--------|-------------|
| [`cflow_mvtec_strict.py`](cflow_mvtec_strict.py) | MVTec AD reference configuration |
| [`cflow_visa.py`](cflow_visa.py) | VisA |

Fresh strict MVTec training with `--protocol author-reference` uses the launch
time in Unix seconds as the RNG seed. BaoIAD records the resolved integer in
the Runner configuration. To repeat a run with a known seed, pass
`--cfg-options randomness.seed=<recorded_seed>`.

To load a native CFlow author checkpoint with the strict MVTec scoring
configuration, run
`python tools/convert_cflow_author_checkpoint.py <author_archive.pt> <bao_checkpoint.pth>`.
The archive must contain the WRN-50-2 encoder and three ordered eight-block
FrEIA decoders. The converter checks the state layout for each scale and
copies the stored permutations. Pass the resulting checkpoint to
`tools/test.py` with the training category.

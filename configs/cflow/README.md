## CFlow-AD

> CFlow-AD: Real-Time Unsupervised Anomaly Detection with Localization via Conditional Normalizing Flows

- **Paper**: [publication](https://arxiv.org/abs/2107.12571)
- **Implementation source**: [upstream repository](https://github.com/gudovskiy/cflow-ad); revision: `b2ebf9e673a0aa46992a3b18367ec066a57bba89`
- **Category**: Normalizing Flow
- **Backbone**: WRN-50-2

CFlow-AD detects anomalies by estimating the likelihood of visual features using conditional normalizing flows. Normalizing flows learn an invertible mapping from the feature distribution to a standard normal distribution, where low-likelihood regions correspond to anomalies. During training, the flow model is trained on normal features to maximize their log-likelihood. At inference, the negative log-likelihood of test features under the learned flow serves as the anomaly score, enabling both image-level detection and pixel-level localization.

### Configs

The strict MVTec validation and test loops normalize per-layer likelihoods over a
complete category on one process. Direct `predict` and the VisA configuration use
batch-local scoring. Set `model.cohort_normalization=False` to select batch-local
scoring. The strict MVTec input pipeline uses PIL Lanczos square resizing,
torchvision normalization, and nearest-neighbor mask resizing with unmodified
mask values. WRN-50-2 uses the author's reflection padding. The strict training
config uses FrEIA's native soft permutations,
samples fiber order from the CPU random stream, and drops the incomplete training
image batch. A fresh worker iterator starts each sub-epoch. The strict
evaluator treats every nonzero mask pixel as anomalous and saves the decoder
checkpoint selected by pixel AUROC. It computes AUPRO using the release's
1,000 descending thresholds, filled eight-connected components and the retained
FPR range up to 0.30.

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

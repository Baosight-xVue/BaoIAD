## FoundAD

> Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors

- **Paper**: [ICLR'2026](https://arxiv.org/abs/2510.01934)
- **Original code**: [ymxlzgy/FoundAD](https://github.com/ymxlzgy/FoundAD)
- **Implementation source**: [Anomalib · foundad](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/foundad)
- **Category**: Few-shot / registration

FoundAD learns from a small set of normal images across categories. The sampling manifest fixes one example each for carpet and grid.

### Configs

| Config | Description |
|--------|-------------|
| [`foundad.py`](foundad.py) | Pooled one-shot training with a frozen sampling manifest |

Place the sampling manifest at `manifests/foundad_carpet_grid_1shot.json` under `BAOIAD_ARTIFACT_ROOT` (default `./artifacts`), or set `train_dataloader.dataset.manifest_path`.

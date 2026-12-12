## MH-PatchCore

> Mahalanobis PatchCore: Covariance-Aware and Streaming-Compatible Industrial Anomaly Detection

- **Paper**: [arXiv'2026](https://arxiv.org/abs/2605.27748)
- **Original code**: [NickF93/MH-PatchCore](https://github.com/NickF93/MH-PatchCore)
- **Implementation source**: [Anomalib · mh_patchcore](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/mh_patchcore)
- **Category**: Feature-memory / density

MH-PatchCore whitens patch embeddings before nearest-neighbor search. Fitting estimates the projection and covariance, then selects the memory bank.

### Configs

| Config | Description |
|--------|-------------|
| [`mhpatchcore.py`](mhpatchcore.py) | Three-pass fit on normal images |
| [`mhpatchcore_author_deploy.py`](mhpatchcore_author_deploy.py) | CPU inference with a shared encoder and per-class state |

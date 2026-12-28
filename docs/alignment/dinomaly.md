# Dinomaly implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>network_dependent</code> — The canonical path may download a model or other external artifact when it is absent locally.
- **Method family:** Reconstruction / ViT
- **Registry entry:** <code>DinomalyDetector</code>
- **Detector module:** <code>baoiad.models.detectors.dinomaly</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2405.14325](https://arxiv.org/abs/2405.14325)
- **Source repository:** [https://github.com/guojiajeremy/Dinomaly](https://github.com/guojiajeremy/Dinomaly)
- **Source revision:** [c5c76d01a2bd7212f1c4b7dfdad14902d0f48cfe](https://github.com/guojiajeremy/Dinomaly/commit/c5c76d01a2bd7212f1c4b7dfdad14902d0f48cfe)
- **Config README:** [configs/dinomaly/README.md](../../configs/dinomaly/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local configuration/evaluation adapters.

## Limitations

- The encoder downloads DINOv2 weights when they are absent locally.
- Referenced raw validation artifacts are not distributed, so the alignment narrative is not independently verifiable from a public clone.

# DSR implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>network_dependent</code> — The canonical path may download a model or other external artifact when it is absent locally.
- **Method family:** Self-supervised synthesis
- **Registry entry:** <code>DSRDetector</code>
- **Detector module:** <code>baoiad.models.detectors.dsr</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2208.01521](https://arxiv.org/abs/2208.01521)
- **Source repository:** [https://github.com/open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Source revision:** [4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a](https://github.com/open-edge-platform/anomalib/commit/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Config README:** [configs/dsr/README.md](../../configs/dsr/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local reimplementation with MMEngine integration and references to external pretrained artifacts.

## Limitations

- The canonical auto setting downloads pretrained VQ-VAE weights when they are absent locally.
- Referenced raw evidence and specific weights are not distributed and require provenance review.

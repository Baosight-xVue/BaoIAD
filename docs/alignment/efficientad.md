# EfficientAD implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>network_dependent</code> — The canonical path may download a model or other external artifact when it is absent locally.
- **Method family:** Knowledge distillation
- **Registry entry:** <code>EfficientADDetector</code>
- **Detector module:** <code>baoiad.models.detectors.efficientad</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2303.14535](https://arxiv.org/abs/2303.14535)
- **Source repository:** [https://github.com/open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Source revision:** [4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a](https://github.com/open-edge-platform/anomalib/commit/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Config README:** [configs/efficientad/README.md](../../configs/efficientad/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local reimplementation with MMEngine integration and explicit references to external pretrained artifacts.

## Limitations

- The alignment record says an official-pretrained 15-category run remains incomplete.
- The detector downloads the referenced pretrained teacher when it is absent locally; its artifact license and checksum are not frozen.
- Referenced raw evidence and weights are not distributed.

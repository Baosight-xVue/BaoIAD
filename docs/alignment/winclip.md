# WinCLIP implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>network_dependent</code> — The canonical path may download a model or other external artifact when it is absent locally.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>WinClipDetector</code>
- **Detector module:** <code>baoiad.models.detectors.winclip</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2303.14814](https://arxiv.org/abs/2303.14814)
- **Source repository:** [https://github.com/open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Source revision:** Not recorded in the release inventory.
- **Config README:** [configs/winclip/README.md](../../configs/winclip/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local reimplementation ported from anomalib with MMEngine integration.

## Limitations

- The alignment record has no readable frozen revision, and missing local weights fall back to network access.
- Referenced raw evidence is not distributed.

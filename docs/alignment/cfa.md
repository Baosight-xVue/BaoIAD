# CFA implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Discriminative
- **Registry entry:** <code>CFADetector</code>
- **Detector module:** <code>baoiad.models.detectors.cfa</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2206.04325](https://arxiv.org/abs/2206.04325)
- **Source repository:** [https://github.com/open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Source revision:** [4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a](https://github.com/open-edge-platform/anomalib/commit/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Config README:** [configs/cfa/README.md](../../configs/cfa/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and an intentional choice of anomalib over conflicting ADer details.

## Limitations

- The current round did not publish a fresh complete 15-category raw result artifact.
- Referenced raw evidence is not distributed.

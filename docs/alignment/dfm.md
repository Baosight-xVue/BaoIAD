# DFM implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Feature-memory / density
- **Registry entry:** <code>DFMDetector</code>
- **Detector module:** <code>baoiad.models.detectors.dfm</code>

## Public references

- **Paper:** [https://arxiv.org/abs/1909.11786](https://arxiv.org/abs/1909.11786)
- **Source repository:** [https://github.com/open-edge-platform/anomalib](https://github.com/open-edge-platform/anomalib)
- **Source revision:** [4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a](https://github.com/open-edge-platform/anomalib/commit/4f6af1acb0ee7b81f54cda036dd9f1c27f63b69a)
- **Config README:** [configs/dfm/README.md](../../configs/dfm/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local feature-modeling/evaluator adapters.

## Limitations

- The alignment record retains a backbone weight-tag provenance caveat.
- Referenced raw evidence is not distributed.

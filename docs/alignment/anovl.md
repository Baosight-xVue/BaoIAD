# AnoVL implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>AnoVLDetector</code>
- **Detector module:** <code>baoiad.models.detectors.anovl</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2308.15939](https://arxiv.org/abs/2308.15939)
- **Source repository:** [https://github.com/hq-deng/AnoVL](https://github.com/hq-deng/AnoVL)
- **Source revision:** [3a70bfdaea6baf1eeb140c5de8155b535bd94833](https://github.com/hq-deng/AnoVL/commit/3a70bfdaea6baf1eeb140c5de8155b535bd94833)
- **Config README:** [configs/anovl/README.md](../../configs/anovl/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local OpenCLIP checkpoint path.

## Limitations

- Canonical configuration points to an absent local OpenCLIP checkpoint.
- Referenced raw evidence is not distributed.

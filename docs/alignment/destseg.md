# DeSTSeg implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Knowledge distillation
- **Registry entry:** <code>DeSTSegDetector</code>
- **Detector module:** <code>baoiad.models.detectors.destseg</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2211.11317](https://arxiv.org/abs/2211.11317)
- **Source repository:** [https://github.com/apple/ml-destseg](https://github.com/apple/ml-destseg)
- **Source revision:** [f6ea31fb5b097698b195f85b1d5e3efaedce9eb6](https://github.com/apple/ml-destseg/commit/f6ea31fb5b097698b195f85b1d5e3efaedce9eb6)
- **Config README:** [configs/destseg/README.md](../../configs/destseg/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration; model and transform sections follow Apple sample code whose custom license, trademark terms, and lack of patent grant require legal review.

## Limitations

- The canonical strict configuration resolves dtd_path='auto' only from a local data/dtd tree and raises when DTD images are absent; those assets are not distributed.
- The corrected mainline is still validation-in-progress and the recorded fresh rerun covers only 10 of 15 categories.
- The config README's full result summary must not be presented as fresh corrected-mainline evidence.

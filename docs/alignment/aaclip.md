# AACLIP implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>AACLIPDetector</code>
- **Detector module:** <code>baoiad.models.detectors.aaclip</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2503.06661](https://arxiv.org/abs/2503.06661)
- **Source repository:** [https://github.com/Mwxinnn/AA-CLIP](https://github.com/Mwxinnn/AA-CLIP)
- **Source revision:** [53db195f230442aa118c246876c94ba1c76139cc](https://github.com/Mwxinnn/AA-CLIP/commit/53db195f230442aa118c246876c94ba1c76139cc)
- **Config README:** [configs/aaclip/README.md](../../configs/aaclip/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local adapter/checkpoint paths.

## Limitations

- The official target adapter checkpoint is not distributed, Stage 2 numerical comparison remains open, and canonical config requires absent local reference assets.

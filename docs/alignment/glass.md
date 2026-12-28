# GLASS implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Self-supervised synthesis
- **Registry entry:** <code>GLASSDetector</code>
- **Detector module:** <code>baoiad.models.detectors.glass</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2407.09359](https://arxiv.org/abs/2407.09359)
- **Source repository:** [https://github.com/cqylunlun/GLASS](https://github.com/cqylunlun/GLASS)
- **Source revision:** [6af03b9d7f7b33a1aebd69cd4c30a41bf020a2d1](https://github.com/cqylunlun/GLASS/commit/6af03b9d7f7b33a1aebd69cd4c30a41bf020a2d1)
- **Config README:** [configs/glass/README.md](../../configs/glass/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local data, loop, optimizer, and evaluator adapters.

## Limitations

- The recorded strict benchmark covers 14 of 15 MVTec categories; screw remains incomplete.
- The canonical strict configuration requires non-distributed foreground masks, a distribution spreadsheet, and DTD data.
- The GLASS model and dataset import pandas unconditionally, but pandas is not declared as a core or method-specific project dependency.
- Referenced raw evidence is not distributed in the public repository.

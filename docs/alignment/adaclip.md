# AdaCLIP implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>AdaCLIPDetector</code>
- **Detector module:** <code>baoiad.models.detectors.adaclip</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2407.15795](https://arxiv.org/abs/2407.15795)
- **Source repository:** [https://github.com/caoyunkang/AdaCLIP](https://github.com/caoyunkang/AdaCLIP)
- **Source revision:** [b762ac40c3f33c77e7e513e48cb436f059d456da](https://github.com/caoyunkang/AdaCLIP/commit/b762ac40c3f33c77e7e513e48cb436f059d456da)
- **Config README:** [configs/adaclip/README.md](../../configs/adaclip/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local implementation following the official prompt and adapter design with MMEngine integration.

## Limitations

- Official checkpoints are external, and referenced raw validation artifacts are not distributed.
- The alignment record reports large per-category gaps and a non-official MVTec-only fallback path that remains unresolved.

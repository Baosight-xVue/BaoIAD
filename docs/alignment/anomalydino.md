# AnomalyDINO implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Few-shot / registration
- **Registry entry:** <code>AnomalyDINODetector</code>
- **Detector module:** <code>baoiad.models.detectors.anomalydino</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2405.14529](https://arxiv.org/abs/2405.14529)
- **Source repository:** [https://github.com/dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO)
- **Source revision:** [b9d1c2648e3a5247437d4d953d907a8f3d994457](https://github.com/dammsi/AnomalyDINO/commit/b9d1c2648e3a5247437d4d953d907a8f3d994457)
- **Config README:** [configs/anomalydino/README.md](../../configs/anomalydino/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and equivalent normalized-dot-product distance in place of the reference FAISS expression.

## Limitations

- The detector is conditionally imported.
- The alignment record says the unified probe CLI remains absent.
- Referenced raw validation artifacts are not distributed.

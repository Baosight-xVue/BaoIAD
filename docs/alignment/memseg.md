# MemSeg implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Reconstruction / ViT
- **Registry entry:** <code>MemSegDetector</code>
- **Detector module:** <code>baoiad.models.detectors.memseg</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2205.00908](https://arxiv.org/abs/2205.00908)
- **Source repository:** [https://github.com/TooTouch/MemSeg](https://github.com/TooTouch/MemSeg)
- **Source revision:** [836bd465a9b14422f92666dc29dc36edce2692d0](https://github.com/TooTouch/MemSeg/commit/836bd465a9b14422f92666dc29dc36edce2692d0)
- **Config README:** [configs/memseg/README.md](../../configs/memseg/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local reimplementation with MMEngine integration, Coordinate Attention, memory, and data-synthesis adapters.

## Limitations

- The revised strict 15-category path has not been freshly rerun, and cross-framework RNG trajectory differences remain.
- Referenced raw evidence is not distributed.

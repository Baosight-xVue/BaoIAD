# MuSc implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>MuScDetector</code>
- **Detector module:** <code>baoiad.models.detectors.musc</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2401.16753](https://arxiv.org/abs/2401.16753)
- **Source repository:** [https://github.com/xrli-U/MuSc](https://github.com/xrli-U/MuSc)
- **Source revision:** [72d58ad56c0cafa2b056bd0aa7676f9c21fccbc4](https://github.com/xrli-U/MuSc/commit/72d58ad56c0cafa2b056bd0aa7676f9c21fccbc4)
- **Config README:** [configs/musc/README.md](../../configs/musc/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MIT-licensed LNAMD, MSM, and RsCIN sections are explicitly marked copied and modified; MMEngine and batched-scoring adapters are added. PatchMaker-related secondary attribution remains to be frozen.

## Limitations

- Copied sections require source-license and modification-notice review.
- The canonical strict configuration requires a non-distributed local OpenCLIP reference tree and fails when it is absent.
- Referenced raw evidence is not distributed.

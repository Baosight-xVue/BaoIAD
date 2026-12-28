# DRAEM implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Self-supervised synthesis
- **Registry entry:** <code>DRAEMDetector</code>
- **Detector module:** <code>baoiad.models.detectors.draem</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2108.07610](https://arxiv.org/abs/2108.07610)
- **Source repository:** [https://github.com/VitjanZ/DRAEM](https://github.com/VitjanZ/DRAEM)
- **Source revision:** [2dbf67397ab5c10a1494e5ae70ab59a25d7c35ef](https://github.com/VitjanZ/DRAEM/commit/2dbf67397ab5c10a1494e5ae70ab59a25d7c35ef)
- **Config README:** [configs/draem/README.md](../../configs/draem/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local reimplementation with MMEngine data synthesis, loss, and evaluation adapters.

## Limitations

- Referenced raw validation artifacts are not distributed, so the alignment narrative is not independently verifiable from a public clone.

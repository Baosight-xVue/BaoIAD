# RD implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Knowledge distillation
- **Registry entry:** <code>ReverseDistillation</code>
- **Detector module:** <code>baoiad.models.detectors.reverse_distillation</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2201.10703](https://arxiv.org/abs/2201.10703)
- **Source repository:** [https://github.com/hq-deng/RD4AD](https://github.com/hq-deng/RD4AD)
- **Source revision:** [6554076872c65f8784f6ece8cfb39ce77e1aee12](https://github.com/hq-deng/RD4AD/commit/6554076872c65f8784f6ece8cfb39ce77e1aee12)
- **Config README:** [configs/rd/README.md](../../configs/rd/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local feature, loss, and evaluator adapters.

## Limitations

- Referenced raw validation artifacts are not distributed, so the alignment narrative is not independently verifiable from a public clone.

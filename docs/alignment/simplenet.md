# SimpleNet implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Discriminative
- **Registry entry:** <code>SimpleNetDetector</code>
- **Detector module:** <code>baoiad.models.detectors.simplenet</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2303.15140](https://arxiv.org/abs/2303.15140)
- **Source repository:** [https://github.com/DonaldRR/SimpleNet](https://github.com/DonaldRR/SimpleNet)
- **Source revision:** [351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b](https://github.com/DonaldRR/SimpleNet/commit/351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b)
- **Config README:** [configs/simplenet/README.md](../../configs/simplenet/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and repository-local optimizer, post-processing, and evaluation adapters.

## Limitations

- Referenced raw validation artifacts are not distributed, so the alignment narrative is not independently verifiable from a public clone.

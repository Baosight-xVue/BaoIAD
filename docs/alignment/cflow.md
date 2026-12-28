# CFlow implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Normalizing flow
- **Registry entry:** <code>CFlowDetector</code>
- **Detector module:** <code>baoiad.models.detectors.cflow</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2107.12571](https://arxiv.org/abs/2107.12571)
- **Source repository:** [https://github.com/gudovskiy/cflow-ad](https://github.com/gudovskiy/cflow-ad)
- **Source revision:** [b2ebf9e673a0aa46992a3b18367ec066a57bba89](https://github.com/gudovskiy/cflow-ad/commit/b2ebf9e673a0aa46992a3b18367ec066a57bba89)
- **Config README:** [configs/cflow/README.md](../../configs/cflow/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local FrEIA implementation with MMEngine transforms and a strict guard for a non-distributed local reference tree.

## Limitations

- Canonical strict configuration requires absent local reference/cflow-ad assets.
- FrEIA is an optional project extra; without it CFlow substitutes a lightweight fallback that is not the declared official-alignment implementation.
- The alignment record says the full archived benchmark item remains incomplete.

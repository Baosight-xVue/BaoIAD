# DifferNet implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Normalizing flow
- **Registry entry:** <code>DifferNetDetector</code>
- **Detector module:** <code>baoiad.models.detectors.differnet</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2008.12577](https://arxiv.org/abs/2008.12577)
- **Source repository:** [https://github.com/marco-rudolph/differnet](https://github.com/marco-rudolph/differnet)
- **Source revision:** [9bdf02686297a093fb206ffeba64b1c0e78182b6](https://github.com/marco-rudolph/differnet/commit/9bdf02686297a093fb206ffeba64b1c0e78182b6)
- **Config README:** [configs/differnet/README.md](../../configs/differnet/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Closely derived flow subnet, permutation, coupling, and density logic with MMEngine integration; the frozen upstream tree has no identifiable redistribution license.

## Limitations

- Redistribution is blocked pending written permission or a documented clean-room replacement.
- The method is image-level; any uniform pixel map is only API compatibility output.

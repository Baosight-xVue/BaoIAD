# AST implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Knowledge distillation
- **Registry entry:** <code>ASTDetector</code>
- **Detector module:** <code>baoiad.models.detectors.ast</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2210.07829](https://arxiv.org/abs/2210.07829)
- **Source repository:** [https://github.com/marco-rudolph/AST](https://github.com/marco-rudolph/AST)
- **Source revision:** [8c243ad9adac68e874f87edc6618aa5ea2827228](https://github.com/marco-rudolph/AST/commit/8c243ad9adac68e874f87edc6618aa5ea2827228)
- **Config README:** [configs/ast/README.md](../../configs/ast/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Closely derived flow, positional-encoding, teacher, and student structures plus MMEngine integration; the frozen upstream tree has no identifiable redistribution license.

## Limitations

- Redistribution is blocked pending written permission or a documented clean-room replacement.
- The alignment record retains an unresolved toothbrush image-level gap.
- Referenced raw validation artifacts are not distributed.

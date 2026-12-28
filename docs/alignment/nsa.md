# NSA implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Self-supervised synthesis
- **Registry entry:** <code>NSADetector</code>
- **Detector module:** <code>baoiad.models.detectors.nsa</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2109.15222](https://arxiv.org/abs/2109.15222)
- **Source repository:** [https://github.com/hmsch/natural-synthetic-anomalies](https://github.com/hmsch/natural-synthetic-anomalies)
- **Source revision:** [919591685307ce030fe27cb77687509dc277189c](https://github.com/hmsch/natural-synthetic-anomalies/commit/919591685307ce030fe27cb77687509dc277189c)
- **Config README:** [configs/nsa/README.md](../../configs/nsa/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local port of synthesis and training semantics with MMEngine integration; the release inventory pins an audit reference even though the historical derivation revision was not recorded.

## Limitations

- The exact historical derivation revision was not recorded; the release inventory pins the current upstream audit tree.
- Referenced raw evidence is not distributed.

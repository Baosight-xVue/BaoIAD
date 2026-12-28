# AnomalyCLIP implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_undistributed_assets</code> — The canonical path requires local assets, checkpoints, support sets, or datasets that are not distributed with the repository.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>AnomalyCLIPOfficialDetector</code>
- **Detector module:** <code>baoiad.models.detectors.anomalyclip_official</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2310.18961](https://arxiv.org/abs/2310.18961)
- **Source repository:** [https://github.com/zqhang/AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP)
- **Source revision:** [3911738c0867544f545a076ad78f3f11d9ecbfdf](https://github.com/zqhang/AnomalyCLIP/commit/3911738c0867544f545a076ad78f3f11d9ecbfdf)
- **Config README:** [configs/anomalyclip/README.md](../../configs/anomalyclip/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration; the public inventory selects the official detector while a legacy detector class remains registered.

## Limitations

- Canonical config requires absent local reference/AnomalyCLIP assets.
- Referenced raw evidence is not distributed.

# SAA+ implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>network_dependent</code> — The canonical path may download a model or other external artifact when it is absent locally.
- **Method family:** Vision-language / foundation
- **Registry entry:** <code>SAADetector</code>
- **Detector module:** <code>baoiad.models.detectors.saa</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2305.10724](https://arxiv.org/abs/2305.10724)
- **Source repository:** [https://github.com/caoyunkang/Segment-Any-Anomaly](https://github.com/caoyunkang/Segment-Any-Anomaly)
- **Source revision:** [ff564ed09bef91d86452f62aa1564e778580513e](https://github.com/caoyunkang/Segment-Any-Anomaly/commit/ff564ed09bef91d86452f62aa1564e778580513e)
- **Config README:** [configs/saaplus/README.md](../../configs/saaplus/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration and ported MVTec prompt definitions.

## Limitations

- Canonical configuration references three absent pretrained files and may implicitly download multi-gigabyte external weights.
- The detector is conditionally imported and raw evidence is not distributed.

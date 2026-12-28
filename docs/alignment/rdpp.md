# RD++ implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Historical evidence
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>blocked_by_optional_dependency</code> — The canonical implementation imports or requires a project extra that a core installation does not provide.
- **Method family:** Knowledge distillation
- **Registry entry:** <code>RDPPDetector</code>
- **Detector module:** <code>baoiad.models.detectors.rdpp</code>

## Public references

- **Paper:** [https://openaccess.thecvf.com/content/CVPR2023/html/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.html](https://openaccess.thecvf.com/content/CVPR2023/html/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.html)
- **Source repository:** [https://github.com/tientrandinh/Revisiting-Reverse-Distillation](https://github.com/tientrandinh/Revisiting-Reverse-Distillation)
- **Source revision:** [7f2ceb7c87e602617b8600e1a498f7ef7f5247d6](https://github.com/tientrandinh/Revisiting-Reverse-Distillation/commit/7f2ceb7c87e602617b8600e1a498f7ef7f5247d6)
- **Config README:** [configs/rdpp/README.md](../../configs/rdpp/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

MMEngine integration plus a vendored MIT-licensed simplex-noise helper that still needs RD++ and OpenSimplex attribution details.

## Limitations

- The canonical strict configuration requires the optional geomloss package for the official Sinkhorn SSOT loss and fails closed when it is absent.
- Referenced raw validation artifacts are not distributed, so the alignment narrative is not independently verifiable from a public clone.

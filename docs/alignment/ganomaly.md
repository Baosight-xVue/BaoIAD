# GANomaly implementation provenance and reproducibility notes

This record describes the core benchmark configuration. See [version 1.2.0 results](../../results/reproduction.csv) for the settings and outputs checked in the paper.

## Core benchmark configuration

- **Validation status:** Partially verified
- **Raw validation files for the original benchmark:** Not included
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Reconstruction / ViT
- **Registry entry:** <code>GanomalyDetector</code>
- **Detector module:** <code>baoiad.models.detectors.ganomaly</code>

## Public references

- **Paper:** [https://arxiv.org/abs/1805.06725](https://arxiv.org/abs/1805.06725)
- **Source repository:** [https://github.com/samet-akcay/ganomaly](https://github.com/samet-akcay/ganomaly)
- **Source revision:** [78da4ea9a99f5b02ab60dd651a18def929176d77](https://github.com/samet-akcay/ganomaly/commit/78da4ea9a99f5b02ab60dd651a18def929176d77)
- **Config README:** [configs/ganomaly/README.md](../../configs/ganomaly/README.md)
- **Core inventory:** [method status](method_status.json)

## Implementation differences

Repository-local encoder-decoder-encoder implementation with MMEngine integration.

## Limitations

- The current strict path supports image-level evaluation only; it must not be presented as having comparable pixel localization evidence.
- Referenced raw evidence is not distributed.

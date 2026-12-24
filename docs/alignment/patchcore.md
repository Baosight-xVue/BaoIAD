# PatchCore implementation provenance and reproducibility notes

This public summary is derived from the [method status inventory](method_status.json). It records the available repository-local provenance and validation boundary; it is not an assertion that the cited paper results can be independently reproduced from a clean public clone.

## Release status

- **Validation status:** Historical evidence
- **Public validation evidence distributed:** No
- **Runtime state:** <code>not_assessed</code> — Runtime availability has not been fully assessed; no clean-clone blocker was established beyond the separately recorded evidence and license limitations.
- **Method family:** Feature-memory / density
- **Registry entry:** <code>PatchCore</code>
- **Detector module:** <code>baoiad.models.detectors.patchcore</code>

## Public references

- **Paper:** [https://arxiv.org/abs/2106.08265](https://arxiv.org/abs/2106.08265)
- **Source repository:** Not recorded in the release inventory.
- **Source revision:** Not recorded in the release inventory.
- **Config README:** [configs/patchcore/README.md](../../configs/patchcore/README.md)
- **Release records:** [method status](method_status.json) · [known exceptions](exceptions.json)

## Implementation differences

Repository-local implementation audited against an unpinned local ADer snapshot, with approximate coreset and MMEngine adapters.

### Released WR50/224 evaluation

The November 2026 audit uses Amazon's published WR50/224 single-model checkpoint with a 10% coreset. The registered historical Bao head produced 1,536-dimensional features in the carpet check. The released index expects 1,024 dimensions. Per-image comparisons with that index use a separately registered release adapter. [Author release recipe](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/README.md)

The native evaluator min–max normalizes image scores over the full category Test cohort and pixel values over all category Test maps, separately. The output comparison checks the raw scores and maps as well as those normalized arrays. The evaluator writes image AUROC, pixel AUROC across all images and pixel AUROC across anomalous images. [Native evaluation entry](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/bin/load_and_evaluate_patchcore.py)

The author's pixel metric utility also chooses the Test precision–recall threshold that maximizes F1 for its diagnostic false-positive and false-negative rates. The per-sample comparison uses continuous scores and maps. Checkpoint, inference settings and comparison fields were fixed before evaluation. [Author metric implementation](https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/metrics.py)

## Limitations

- The implementation reference has no recorded public revision in the alignment page.
- Referenced raw validation artifacts are not distributed.

Inventory assessment: <code>2026-07-15</code> against <code>upstream/master@e93614a01204c441fc85511765879ae031a360bb</code>.

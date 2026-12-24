## PatchCore

> PatchCore: Towards Total Recall in Industrial Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2106.08265)
- **Author release reference**: [Amazon PatchCore revision `fcaa92f`](https://github.com/amazon-science/patchcore-inspection/tree/fcaa92f124fb1ad74a7acf56726decd4b27cbcad)
- **Category**: Memory Bank
- **Backbone**: WRN-50-2

PatchCore builds a memory bank of core patch features from normal training data using greedy coreset subsampling for anomaly detection. The key innovation is the coreset subsampling that selects a small representative subset of patch features, reducing memory and computation while preserving detection accuracy. No model training is required — only feature extraction and coreset selection on normal images. At inference, anomaly scores are computed as the distance from each test patch feature to its nearest neighbor in the coreset memory bank, with both image-level and pixel-level scores.

### Configs

| Config | Description |
|--------|-------------|
| [`patchcore_wrn50_256_mvtec_strict.py`](patchcore_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`patchcore_wrn50_224_mvtec_amazon_release.py`](patchcore_wrn50_224_mvtec_amazon_release.py) | Amazon WR50-224 index inference |
| [`patchcore_wrn50_256_visa.py`](patchcore_wrn50_256_visa.py) | VisA |

For the Amazon release config, run `tools/test.py` with `model.index_path`
pointing to `nnscorer_search_index.faiss` from the matching category in the
`IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1` release. Set `model.category` and
`test_dataloader.dataset.cls_names` accordingly. This inference recipe uses
WRN-50-2 ImageNet V1 weights, 1024-dimensional patch embeddings, and squared
FAISS L2 distances. Image scores are the maximum raw patch distance. Map
resizing and Gaussian smoothing run on the separate localization output.
Use `--cpu` with CPU FAISS. CUDA scoring requires GPU-enabled FAISS.

The release evaluator min-max normalizes image scores and pixel maps separately
over the category. It reports image AUROC, pixel AUROC over the full category,
and `anomaly_pixel_auroc` over images with a nonempty mask. Author AUROC
evaluation requires both normal and anomalous examples.

To fit the same WR50-224 recipe on one normal training category, run
`python tools/fit_patchcore_amazon.py --data-root /path/to/mvtec_ad --category carpet --output carpet.faiss`.
Set `model.index_path` to this output for scoring. Fitting uses the entire
ordered normal training pool, the author's 128-dimensional projection, and a
10% coreset. The fit command reads the train split and defaults to seed 0 with
CPU execution.

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.9794±0.0000 | 0.9790±0.0000 | 0.9152±0.0000 | 0.6505±0.0000 | 0.0000±0.0000 | 0.0000±0.0000 |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.8896 | 0.9770 | 0.8700 | 0.4075 | 0.9071 | 0.3834 | 0.8492 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 6.58 | 152.0 | 256 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Feature-memory / density** family. The [implementation provenance and reproducibility record](../../docs/alignment/patchcore.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **historical evidence**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->

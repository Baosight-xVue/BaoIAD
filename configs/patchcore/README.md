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

## PatchCore

- **Paper**: [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- **Author release reference**: [Amazon PatchCore revision `fcaa92f`](https://github.com/amazon-science/patchcore-inspection/tree/fcaa92f124fb1ad74a7acf56726decd4b27cbcad)
- **Category**: Memory bank
- **Backbone**: Wide ResNet-50-2

PatchCore selects a coreset of normal patch features and scores each query patch by
its distance to the nearest stored feature. The 256 px configuration takes its image
score from the postprocessed map. The 224 px Amazon release uses the raw patch
distances.

### Configurations

| Config | Description |
|--------|-------------|
| [`patchcore_wrn50_256_mvtec_strict.py`](patchcore_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`patchcore_wrn50_224_mvtec_amazon_release.py`](patchcore_wrn50_224_mvtec_amazon_release.py) | Amazon WR50-224 index inference |
| [`patchcore_wrn50_256_visa.py`](patchcore_wrn50_256_visa.py) | VisA |
| [`patchcore_wrn50_224_mvtec_amazon_deploy.py`](patchcore_wrn50_224_mvtec_amazon_deploy.py) | Amazon deployment with a shared encoder and category-specific FAISS indexes |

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

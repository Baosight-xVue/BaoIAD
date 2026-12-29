## AnoVL

- **Paper**: [Bootstrap Fine-Grained Vision-Language Alignment for Unified Zero-Shot Anomaly Localization](https://arxiv.org/abs/2308.15939)
- **Implementation source**: [hq-deng/AnoVL](https://github.com/hq-deng/AnoVL) (`3a70bfdaea6baf1eeb140c5de8155b535bd94833`)
- **Category**: Vision-language
- **Backbone**: OpenCLIP `ViT-B-16-plus-240`

AnoVL adapts a vision-language model to each test image without labels. Use the
release configurations to reproduce the view order, optimizer state and score
aggregation of the original evaluation.

### Configurations

| Config | Description |
|--------|-------------|
| [`anovl_vitb16plus_240_mvtec_strict.py`](anovl_vitb16plus_240_mvtec_strict.py) | BaoIAD test-time adaptation on MVTec AD |
| [`anovl_vitb16plus_240_visa.py`](anovl_vitb16plus_240_visa.py) | BaoIAD test-time adaptation on VisA |
| [`anovl_author_deploy.py`](anovl_author_deploy.py) | MVTec AD deployment with a separate image encoder graph |

The [MVTec AD release config](anovl_author_mvtec.py) and
[VisA release config](anovl_author_visa.py) use the author's ordered
`meta.json`, bundled OpenCLIP and one AdamW state per category. For each image,
AnoVL resets the adapter parameters and takes five adaptation steps.
MVTec AD uses 22 views for the image score. VisA tiles each image and merges the
localization scores. The VisA config enables deterministic algorithms.

Put the pinned AnoVL checkout and its tokenizer files on `PYTHONPATH`.
Set `model.weights` to the original
`vit_b_16_plus_240-laion400m_e32-699c4b84.pt` file and
`test_dataloader.dataset.data_root` to the dataset containing the ordered
`meta.json`. Run `tools/test.py` with the chosen configuration, no BaoIAD
checkpoint argument, and `--offline`. For deterministic VisA CUDA execution,
set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch. To reproduce the complete
author sequence, include all metadata categories in the existing order.

The MVTec AD and VisA release configurations report image AUROC, maximum F1 and
trapezoidal PR area (`image_aupr`), plus pixel AUROC, maximum F1, AP and
AUPRO. The evaluator retains the native heatmap grid and uses the author
PRO sweep over 200 steps with FPR strictly below 0.30. Outputs use the
0–1 scale. The author tables round percentages to one decimal place.

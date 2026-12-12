## AnoVL

> AnoVL: Self-Supervised Anomaly Detection by Contrastive Learning

- **Paper**: [publication](https://arxiv.org/abs/2308.15939)
- **Implementation source**: [upstream repository](https://github.com/hq-deng/AnoVL); revision: `3a70bfdaea6baf1eeb140c5de8155b535bd94833`
- **Category**: Vision-Language
- **Backbone**: OpenCLIP-ViT/L-14

AnoVL performs self-supervised anomaly detection by contrastive learning of visual-linguistic representations. It aligns CLIP's visual and textual features for normal patterns through contrastive learning, while anomalies naturally deviate from the aligned normal manifold. The method trains projection heads that map visual and textual features into a shared space where normal features cluster tightly. At inference, anomaly scores are computed from the distance between visual features and the nearest normal textual prototype in the shared space.

### Configs

| Config | Description |
|--------|-------------|
| [`anovl_vitb16plus_240_mvtec_strict.py`](anovl_vitb16plus_240_mvtec_strict.py) | Historical BaoIAD MVTec AD recipe |
| [`anovl_vitb16plus_240_visa.py`](anovl_vitb16plus_240_visa.py) | Historical BaoIAD VisA recipe |

The [MVTec release config](anovl_author_mvtec.py) and
[VisA release config](anovl_author_visa.py) use the author's ordered
`meta.json`, bundled OpenCLIP and one AdamW state per category. Each sample
resets the adapter parameters and performs five adaptation steps. MVTec
uses 22 views for the image score. VisA tiles each image and merges the
localization scores. The VisA config enables deterministic algorithms.

Use the author checkout at `3a70bfdaea6baf1eeb140c5de8155b535bd94833` on
`PYTHONPATH`, including its tokenizer files. Set `model.weights` to the original
`vit_b_16_plus_240-laion400m_e32-699c4b84.pt` file and
`test_dataloader.dataset.data_root` to the dataset containing the ordered
`meta.json`. Run `tools/test.py` with the chosen configuration, no BaoIAD
checkpoint argument, and `--offline`. For deterministic VisA CUDA execution,
set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch. To reproduce the complete
author sequence, include all metadata categories in the existing order.

The MVTec and VisA author configurations report image AUROC, maximum F1 and
trapezoidal PR area (`image_aupr`), plus pixel AUROC, maximum F1, AP and
AUPRO. The evaluator retains the native heatmap grid and uses the author
PRO sweep over 200 steps with FPR strictly below 0.30. Outputs use the
0–1 scale. The author tables round percentages to one decimal place.

## AnomalyDINO

> AnomalyDINO: DINOv2 for Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2405.14529)
- **Implementation source**: [upstream repository](https://github.com/dammsi/AnomalyDINO); revision: `b9d1c2648e3a5247437d4d953d907a8f3d994457`
- **Category**: Vision-Language
- **Backbone**: DINOv2 ViT-S/14 by default in the author release, with a separate ViT-B/14 configuration

AnomalyDINO leverages DINOv2's self-supervised features for anomaly detection by computing patch-level distances between test and reference features. The key insight is that DINOv2 produces semantically meaningful features without supervision, making it naturally suited for anomaly detection. No training is required — the method stores reference patch features from normal images and compares test features against them. At inference, anomaly scores are computed as the minimum distance between each test patch feature and the reference feature bank, with both image-level and pixel-level scores derived from these distances.

### Configs

| Config | Description |
|--------|-------------|
| [`anomalydino_author_vits14_448_mvtec.py`](anomalydino_author_vits14_448_mvtec.py) | Author default S/14, 1-shot agnostic MVTec AD |
| [`anomalydino_author_vitb14_448_mvtec.py`](anomalydino_author_vitb14_448_mvtec.py) | Author scoring with the released B/14 encoder |
| [`anomalydino_vitb14_448_mvtec_strict.py`](anomalydino_vitb14_448_mvtec_strict.py) | MVTec AD reference configuration |
| [`anomalydino_vitb14_448_visa.py`](anomalydino_vitb14_448_visa.py) | VisA |

For either author configuration, use one category and set `model.backbone_weights`
to its released DINOv2 weights. Put the pinned author and DINOv2 hub checkouts
under `third_party/AnomalyDINO` and `third_party/dinov2`, or set source paths in the
configuration, including `test_evaluator.author_source`. The default uses GPU FAISS. Set `model.faiss_on_cpu=True` for
CPU comparisons. Keep `PYTHONHASHSEED` fixed when replaying the original
defect-group visitation order. The scoring pipeline retains the example PCA
calls to preserve the reference RNG state. The author evaluator reports image
AUROC, AP and maximum F1, plus pixel AUROC, maximum F1 and AUPRO.
It uses the native heatmap sizes and integrates the author PRO curve up to FPR 0.30.

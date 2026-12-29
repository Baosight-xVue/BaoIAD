## AnomalyDINO

- **Paper**: [AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2](https://arxiv.org/abs/2405.14529)
- **Implementation source**: [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO) (`b9d1c2648e3a5247437d4d953d907a8f3d994457`)
- **Category**: Few-shot patch matching
- **Backbone**: DINOv2 ViT-S/14 or ViT-B/14

AnomalyDINO compares test patches with a bank of normal DINOv2 patch features.
The default author configuration builds the bank from one normal image per
category using ViT-S/14. Match the encoder to the bank when reloading it.

### Configurations

| Config | Description |
|--------|-------------|
| [`anomalydino_author_vits14_448_mvtec.py`](anomalydino_author_vits14_448_mvtec.py) | Author default S/14, 1-shot agnostic MVTec AD |
| [`anomalydino_author_vitb14_448_mvtec.py`](anomalydino_author_vitb14_448_mvtec.py) | Author scoring with the released B/14 encoder |
| [`anomalydino_vitb14_448_mvtec_strict.py`](anomalydino_vitb14_448_mvtec_strict.py) | MVTec AD reference configuration |
| [`anomalydino_vitb14_448_visa.py`](anomalydino_vitb14_448_visa.py) | VisA |
| [`anomalydino_author_deploy.py`](anomalydino_author_deploy.py) | Deployment with a fitted ViT-B/14 bank and GPU FAISS |

For either author evaluation configuration, select one category and set
`model.backbone_weights` to the matching DINOv2 weights. Place the pinned
repositories in `third_party/AnomalyDINO` and `third_party/dinov2`, or
override the source paths, including `test_evaluator.author_source`.
The default search uses GPU FAISS. Set `model.faiss_on_cpu=True` for CPU search.

To reproduce the original order of defect groups, fix `PYTHONHASHSEED`.
The scoring pipeline keeps the reference PCA calls to preserve the random
number sequence. The evaluator reports image AUROC, AP and maximum F1,
plus pixel AUROC, maximum F1 and AUPRO.
It uses the native heatmap sizes and integrates the author PRO curve up to FPR 0.30.

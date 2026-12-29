## MuSc

> MuSc: Mutual Scoring of Pseudo Pairs for Zero-Shot Anomaly Classification and Segmentation

- **Paper**: [publication](https://arxiv.org/abs/2401.16753)
- **Implementation source**: [upstream repository](https://github.com/xrli-U/MuSc); revision: `72d58ad56c0cafa2b056bd0aa7676f9c21fccbc4`
- **Category**: Vision-Language
- **Backbone**: OpenCLIP-ViT/L-14

MuSc performs zero-shot anomaly detection by mutual scoring of pseudo-pairs between test and reference images using CLIP features. The key idea is to score each test patch against all reference patches without any training, using CLIP's pre-aligned visual features. No training is required — the method computes pairwise similarity scores between test and reference CLIP features at inference time. Anomaly scores are derived from the minimum similarity to reference patches, with both image-level and pixel-level scores available.

### Configs

| Config | Description |
|--------|-------------|
| [`musc_author_vitl14_336_518_mvtec.py`](musc_author_vitl14_336_518_mvtec.py) | Author CLIP, LNAMD, MSM and RsCIN on MVTec AD |
| [`musc_vitl14_336_518_mvtec_strict.py`](musc_vitl14_336_518_mvtec_strict.py) | MVTec AD reference configuration |
| [`musc_vitl14_336_518_visa.py`](musc_vitl14_336_518_visa.py) | VisA |

The author configuration uses the pinned MuSc checkout under `third_party/MuSc`
and its OpenCLIP dependencies. Set `model.backbone.ref_cache_dir` to the
directory holding the published OpenAI CLIP checkpoint for an offline run.
Supply one category in `test_dataloader.dataset.cls_names`. Use the complete,
ordered category in one process, with the configured batch size of four.
MuSc scores the unlabeled images against one another, so changing the pool
changes the result. The author evaluator reports AUROC, maximum F1 and AP
for both images and pixels. It computes PRO with the author's 200-step
threshold sweep and rescales the retained FPR range below 0.30.

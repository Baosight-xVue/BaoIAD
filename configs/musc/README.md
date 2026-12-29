## MuSc

- **Paper**: [MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images](https://arxiv.org/abs/2401.16753)
- **Implementation source**: [xrli-U/MuSc](https://github.com/xrli-U/MuSc) (`72d58ad56c0cafa2b056bd0aa7676f9c21fccbc4`)
- **Category**: Zero-shot patch matching
- **Backbone**: CLIP ViT-L/14@336px

MuSc uses the other unlabeled images in the same category as references for each
query. It compares local CLIP features across images and refines the image scores
using relationships within the group. Changing the test pool can change an
individual prediction.

### Configurations

| Config | Description |
|--------|-------------|
| [`musc_author_vitl14_336_518_mvtec.py`](musc_author_vitl14_336_518_mvtec.py) | Author CLIP, LNAMD, MSM and RsCIN on MVTec AD |
| [`musc_vitl14_336_518_mvtec_strict.py`](musc_vitl14_336_518_mvtec_strict.py) | MVTec AD reference configuration |
| [`musc_vitl14_336_518_visa.py`](musc_vitl14_336_518_visa.py) | VisA |
| [`musc_author_deploy.py`](musc_author_deploy.py) | Deployment for a group of images from the same category |

The author configuration uses the pinned MuSc checkout under `third_party/MuSc`
and its OpenCLIP dependencies. Set `model.backbone.ref_cache_dir` to the
directory holding the published OpenAI CLIP checkpoint for an offline run.
Supply one category in `test_dataloader.dataset.cls_names`. Use the complete,
ordered category in one process, with the configured batch size of four.
MuSc scores the unlabeled images against one another, so changing the pool
changes the result. The author evaluator reports AUROC, maximum F1 and AP
for both images and pixels. It computes PRO with the author's 200-step
threshold sweep and rescales the retained FPR range below 0.30.

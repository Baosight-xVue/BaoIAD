## NSA

> NSA: Natural Synthetic Anomalies for Self-Supervised Anomaly Detection and Segmentation

- **Paper**: [publication](https://arxiv.org/abs/2109.15222)
- **Implementation source**: [upstream repository](https://github.com/hmsch/natural-synthetic-anomalies); revision: `919591685307ce030fe27cb77687509dc277189c`
- **Category**: Other
- **Backbone**: ResNet-18 encoder-decoder for the strict MVTec reference

NSA generates natural synthetic anomalies by pasting patches from other images onto training samples for self-supervised anomaly detection. The key innovation is creating more realistic synthetic anomalies compared to random noise, as the pasted patches contain real image content that blends naturally. During training, a segmentation model learns to detect these synthetic perturbations on augmented training images. At inference, the segmentation model outputs pixel-level anomaly predictions for real anomalies.

### Configs

The strict MVTec training config selects the initial synthesis source in the
parent dataset and uses sigmoid followed by BCE. Its one-step verification covers
the bottle and carpet reference variants at the published seed 923874273. Fresh PyTorch-seeded workers are
created for each iterator. The MVTec recipe uses Train for its periodic
preview and saves the terminal checkpoint. Benchmark evaluation uses that
checkpoint after training. The VisA adaptation retains its own loader and
validation settings.

| Config | Description |
|--------|-------------|
| [`nsa_rn18_256_mvtec_strict.py`](nsa_rn18_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`nsa_rn18_256_visa.py`](nsa_rn18_256_visa.py) | VisA |

The strict MVTec evaluator uses the author's PRO calculation with eight-connected
regions, whole-category ROC thresholds, and interpolation at FPR 0.30.

To use an author ResNet-18 archive for scoring, run
`python tools/convert_nsa_author_checkpoint.py <author_archive.pt> <bao_checkpoint.pth>`.
The converter accepts the final model state or the intermediate
`model_state_dict` layout. Pass the resulting checkpoint to `tools/test.py`
with the matching category and the strict MVTec config.

The strict MVTec training command uses 560 epochs for hazelnut, metal nut
and screw, and 320 epochs for the other categories. It applies the class
budget to both the training loop and cosine schedule. An explicit
`train_cfg.max_epochs` override shortens the run while preserving the
reference schedule, which can be changed separately with
`param_scheduler.0.T_max`.

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.8490±0.0149 | 0.9311±0.0047 | 0.7956±0.0101 | 0.2769±0.0273 | 0.6549±0.0132 | 0.0501±0.0104 |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.6349 | 0.8196 | 0.7595 | 0.1179 | 0.7158 | 0.0847 | 0.4687 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 3.54 | 282.7 | 256 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Self-supervised synthesis** family. The [implementation provenance and reproducibility record](../../docs/alignment/nsa.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **historical evidence**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->

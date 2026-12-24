## AST

> AST: Asymmetric Student-Teacher for Anomaly Detection

- **Paper**: [publication](https://arxiv.org/abs/2210.07829)
- **Implementation source**: [upstream repository](https://github.com/marco-rudolph/AST); revision: `8c243ad9adac68e874f87edc6618aa5ea2827228`
- **Category**: Knowledge Distillation
- **Backbone**: EfficientNet-B5, block 35

AST fits a normalizing-flow teacher on normal-image features. A residual CNN
student then learns to predict the frozen teacher's outputs. The channel-mean
squared residual forms the anomaly map. The RGB scoring path reports the
native-map mean and the maximum after bicubic upsampling.

### Configs

The strict RGB MVTec config uses the author's EfficientNet-PyTorch B5 release
weights and extracts block 35. Set `model.backbone.weights_path` to the verified
`efficientnet-b5-b6417697.pth` file or place it in the Torch Hub checkpoint
directory. This path was verified with EfficientNet-PyTorch 0.7.1. The VisA
configuration retains its existing timm backbone and input pipeline.

The strict RGB model accepts the author training scripts' separate
`model.teacher_checkpoint` and `model.student_checkpoint` files. Each file
contains the corresponding network's state dictionary. With BaoIAD's
two-stage training command, the student stage loads the teacher checkpoint
written by the teacher stage. Both initialization and loss reduction follow
the author's pre-extracted RGB training path. During training, the reference
observer reports mean- and max-based image AUROC from the native 24×24 map
every 24 epochs. Independent evaluation computes the image maximum and pixel
scores from the bicubic 192×192 map.

| Config | Description |
|--------|-------------|
| [`ast_effnet_b5_768_mvtec_strict.py`](ast_effnet_b5_768_mvtec_strict.py) | MVTec AD reference configuration |
| [`ast_effnet_b5_768_visa.py`](ast_effnet_b5_768_visa.py) | VisA |

<!-- BaoIAD repo-local evidence: start -->

### MVTec AD result summary

| #cat | img mean±std | pxl mean±std | AUPRO mean±std | AUPIMO mean±std | iECE mean±std | pECE mean±std |
|---|---|---|---|---|---|---|
| 15 | 0.9867±0.0005 | 0.9548±0.0002 | 0.8625±0.0028 | — | — | — |

### VisA result summary

| img_AUROC | pxl_AUROC | img_F1max | pxl_F1max | img_AP | pxl_AP | AUPRO | cats |
|---|---|---|---|---|---|---|---|
| 0.9258 | 0.9177 | 0.8877 | 0.3284 | 0.9436 | 0.2479 | 0.7256 | 12/12 |

### Speed summary

| avg_ms_per_img | fps | img_size | forward_mode |
|---|---|---|---|
| 17.84 | 56.1 | 768 | predict |

### Alignment note

This method is part of the repo-local BaoIAD inventory under the **Knowledge distillation** family. The [implementation provenance and reproducibility record](../../docs/alignment/ast.md) is indexed by the [public method-status manifest](../../docs/alignment/method_status.json). Its manifest validation state is **partially verified**. Referenced raw evidence is not distributed with this repository. The result tables above are historical repository summaries, not a unified public ranking, and should be interpreted according to that manifest state.

<!-- BaoIAD repo-local evidence: end -->

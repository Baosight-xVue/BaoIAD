## AST

- **Paper**: [Asymmetric Student-Teacher Networks for Industrial Anomaly Detection](https://arxiv.org/abs/2210.07829)
- **Implementation source**: [marco-rudolph/AST](https://github.com/marco-rudolph/AST) (`8c243ad9adac68e874f87edc6618aa5ea2827228`)
- **Category**: Knowledge distillation
- **Backbone**: EfficientNet-B5 (block 35 for MVTec AD)

AST fits a normalizing-flow teacher on normal-image features. A residual CNN
student then learns to predict the frozen teacher's outputs. The channel-mean
squared residual forms the anomaly map. The RGB scoring path reports the
native-map mean and the maximum after bicubic upsampling.

### Configurations

For MVTec AD, set `model.backbone.weights_path` to `efficientnet-b5-b6417697.pth`
or place the file in the Torch Hub checkpoint directory. This configuration
uses EfficientNet-PyTorch 0.7.1. The VisA configuration uses timm and a
separate input pipeline.

To load the two state dictionaries from the original training scripts, set
`model.teacher_checkpoint` and `model.student_checkpoint` separately. In
two-stage training, BaoIAD loads the teacher checkpoint before training the
student. Every 24 epochs it evaluates image AUROC with the mean and maximum
of the native 24×24 map. The standalone RGB evaluator takes the maximum and
pixel scores from the 192×192 map after bicubic interpolation.

| Config | Description |
|--------|-------------|
| [`ast_effnet_b5_768_mvtec_strict.py`](ast_effnet_b5_768_mvtec_strict.py) | MVTec AD reference configuration |
| [`ast_effnet_b5_768_visa.py`](ast_effnet_b5_768_visa.py) | VisA |
| [`ast_paper_rgb_release.py`](ast_paper_rgb_release.py) | Inference with the published RGB student |

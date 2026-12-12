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

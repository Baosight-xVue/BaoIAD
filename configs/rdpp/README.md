## RD++

- **Paper**: [Revisiting Reverse Distillation for Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2023/html/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.html)
- **Implementation source**: [tientrandinh/Revisiting-Reverse-Distillation](https://github.com/tientrandinh/Revisiting-Reverse-Distillation) (`7f2ceb7c87e602617b8600e1a498f7ef7f5247d6`)
- **Category**: Knowledge distillation
- **Backbone**: Wide ResNet-50-2

RD++ learns a projection of the teacher features before passing them through the
bottleneck and student. A single forward pass produces the teacher and student
features. The detector upsamples and sums their layerwise cosine distances, then
takes the peak of the smoothed map.

### Configurations

| Config | Description |
|--------|-------------|
| [`rdpp_wrn50_256_mvtec_strict.py`](rdpp_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`rdpp_wrn50_256_visa.py`](rdpp_wrn50_256_visa.py) | VisA |
| [`rdpp_author_deploy.py`](rdpp_author_deploy.py) | Deployment with an MVTec AD category checkpoint |

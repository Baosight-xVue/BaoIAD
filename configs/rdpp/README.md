## RD++

> RD++: Anomaly Detection via Iterative Reverse Distillation

- **Paper**: [publication](https://openaccess.thecvf.com/content/CVPR2023/html/Tien_Revisiting_Reverse_Distillation_for_Anomaly_Detection_CVPR_2023_paper.html)
- **Implementation source**: [upstream repository](https://github.com/tientrandinh/Revisiting-Reverse-Distillation); revision: `7f2ceb7c87e602617b8600e1a498f7ef7f5247d6`
- **Category**: Knowledge Distillation
- **Backbone**: WRN-50-2

RD++ extends Reverse Distillation with iterative approximation for anomaly detection. The key innovation is progressively refining the student's inversion through multiple iterations, allowing it to better capture complex normal feature distributions while still failing on anomalies. During training, the student network with iterative refinement is trained to match the teacher's features on normal images. At inference, the accumulated discrepancy across iterations serves as the anomaly score, providing more sensitive detection than single-pass reverse distillation.

### Configs

| Config | Description |
|--------|-------------|
| [`rdpp_wrn50_256_mvtec_strict.py`](rdpp_wrn50_256_mvtec_strict.py) | MVTec AD reference configuration |
| [`rdpp_wrn50_256_visa.py`](rdpp_wrn50_256_visa.py) | VisA |

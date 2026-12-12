## L2BT

> Learning to Be a Transformer to Pinpoint Anomalies

- **Paper**: [IEEE Access'2025](https://doi.org/10.1109/ACCESS.2025.3582900)
- **Project**: [alex-costanzino/learning_to_be_a_transformer](https://github.com/alex-costanzino/learning_to_be_a_transformer)
- **Implementation source**: [Anomalib · l2bt](https://github.com/open-edge-platform/anomalib/tree/0cc8e6331a2a667fdb286b981d335393dc846383/src/anomalib/models/image/l2bt)
- **Category**: Knowledge distillation

L2BT trains a student to predict intermediate transformer features. Differences between teacher and student features highlight anomalies.

### Configs

| Config | Description |
|--------|-------------|
| [`l2bt.py`](l2bt.py) | Square padding and 224 px training |
| [`l2bt_author_deploy.py`](l2bt_author_deploy.py) | Deploy the single-class VisA checkpoint |

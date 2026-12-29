## U-Flow

- **Paper**: [U-Flow: A U-shaped Normalizing Flow for Anomaly Detection with Unsupervised Threshold](https://arxiv.org/abs/2211.12353)
- **Implementation source**: [mtailanian/uflow](https://github.com/mtailanian/uflow) (`d6217844836790773f2c4b91ff3046c59b23f027`)
- **Category**: Normalizing flow
- **Backbone**: Multi-scale CaiT (`mcait`)

U-Flow models features from two CaiT encoders with a U-shaped normalizing flow. The
default image score is the maximum of the likelihood-based anomaly map. Set
`model.compute_nfa_in_predict=True` to also return the number-of-false-alarms map
and its maximum.

### Configurations

| Config | Description |
|--------|-------------|
| [`uflow_mcait_448_mvtec_strict.py`](uflow_mcait_448_mvtec_strict.py) | MVTec AD reference configuration |
| [`uflow_mcait_448_visa.py`](uflow_mcait_448_visa.py) | VisA |
| [`uflow_author_deploy.py`](uflow_author_deploy.py) | Deployment with the released AUC checkpoint by default |

"""Author AnomalyDINO evaluation with the published DINOv2 B/14 weights."""

_base_ = ['./anomalydino_author_vits14_448_mvtec.py']

source_variant = 'anomalydino-author-b9d1c26-vitb14-agnostic-k1'
model = dict(model_name='dinov2_vitb14')

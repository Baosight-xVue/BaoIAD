"""Inference config for the original 768px CS-Flow architecture.

Bind model.author_backbone_weights to the EfficientNet-B5 author weights and
load a BaoIAD checkpoint converted from the corresponding author flow.
"""

_base_ = ['./csflow.py']

source_variant = 'csflow-author-88a13b8b3c6e-768'
inference_only = True
img_size = 768
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask'),
    dict(type='CSFlowAuthorInput', image_size=img_size),
    dict(type='PackADInputs'),
]

model = dict(
    input_size=(768, 768),
    pre_trained=False,
    author_backbone_weights='',
    author_permutations=True,
    author_score_reduction=True,
    anomaly_map_mode='max',
)
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
test_evaluator = dict(_delete_=True, type='CSFlowAuthorMetric')
train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
val_evaluator = None

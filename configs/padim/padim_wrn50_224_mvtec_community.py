"""Evaluate a fitted 224px PaDiM state with the Anomalib distance contraction."""
_base_ = ['./padim_wrn50_256_mvtec_strict.py']

source_variant = 'padim-anomalib-0cc8e633-distance'
inference_only = True
model = dict(community_contraction=True, backbone=dict(pretrained=False))
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='ResizeAD', size=256, backend='pillow',
         official_pil=True, pil_interpolation='bicubic'),
    dict(type='CenterCrop', size=224),
    dict(type='NormalizeAD'),
    dict(type='PackADInputs'),
]
test_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

"""Evaluate an RD4AD-aligned width-128 checkpoint with source scoring."""

_base_ = ['./rd_wrn50_256_mvtec_strict.py']

source_variant = 'rd4ad-6554076-wrn50'
inference_only = True
custom_imports = dict(imports=['baoiad.registration', 'baoiad.datasets.transforms.rd4ad'])
model = dict(
    backbone=dict(pretrained=False),
    ocbe_width_per_group=128,
    reference_score_precision='float64',
)
test_dataloader = dict(
    dataset=dict(multi_class=False, pipeline=[dict(type='RD4ADInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='RD4ADAuthorMetric')
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

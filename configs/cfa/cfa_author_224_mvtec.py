"""Evaluate the fitted CFA WRN50-2 author state on one MVTec AD category."""

_base_ = ['../_base_/default_runtime.py', '../_base_/datasets/mvtec_ad.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.cfa_author'])
source_variant = 'cfa-author-07080868-wrn50-2'
inference_only = True
model = dict(type='CFAAuthorDetector', category='', task_checkpoint='')
test_dataloader = dict(
    batch_size=4,
    dataset=dict(multi_class=False, pipeline=[dict(type='CFAAuthorInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='CFAAuthorMetric')
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
custom_hooks = []

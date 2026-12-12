"""Full-category MVTec AD evaluation with the published MuSc operators."""

_base_ = ['./musc_vitl14_336_518_mvtec_strict.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.musc_author'])
source_variant = 'musc-author-72d58ad-clip-518'
inference_only = True
model = dict(type='MuScAuthorDetector')
test_dataloader = dict(
    dataset=dict(multi_class=False, pipeline=[dict(type='MuScAuthorInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='MuScAuthorMetric')
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

"""Author-default AnomalyDINO scoring on one MVTec AD category."""

_base_ = ['./anomalydino_vitb14_448_mvtec_strict.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.anomalydino_author'])
author_source = 'third_party/AnomalyDINO'
source_variant = 'anomalydino-author-b9d1c26-vits14-agnostic-k1'
inference_only = True
benchmark_eval_only = True
model = dict(
    _delete_=True, type='AnomalyDINOAuthorDetector', model_name='dinov2_vits14',
    author_source=author_source, backbone_source='third_party/dinov2', backbone_weights='',
)
test_dataloader = dict(
    num_workers=0, persistent_workers=False,
    dataset=dict(type='AnomalyDINOAuthorDataset', author_source=author_source, multi_class=False,
                 pipeline=[dict(type='LoadImage'), dict(type='LoadMask'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='AnomalyDINOAuthorMetric', author_source=author_source)
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

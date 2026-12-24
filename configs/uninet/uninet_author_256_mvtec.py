"""UniNet author-network inference with one category's compatible trained state."""
_base_ = ['../_base_/default_runtime.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.models.detectors.uninet_author'],
    allow_failed_imports=False,
)
source_variant = 'uninet-0c211bac-author-oc'
inference_only = True
data_root = 'data/mvtec_ad'
category = 'carpet'
model = dict(
    type='UniNetAuthorDetector', category=category, task_checkpoint='',
    source_teacher_checkpoint='',
)
test_dataloader = dict(
    batch_size=1, num_workers=0, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MVTecADDataset', data_root=data_root, cls_names=[category], split='test',
        pipeline=[dict(type='UniNetAuthorInput'), dict(type='PackADInputs')],
    ),
)
test_evaluator = dict(type='UniNetAuthorMetric')
test_cfg = dict(type='ADTestLoop')
val_cfg = None
custom_hooks = []

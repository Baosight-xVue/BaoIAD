"""Runinho's image-level Gaussian scorer with a fitted local backbone."""
_base_ = ['./cutpaste_rn18_256_mvtec_strict.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.cutpaste_community'],
    allow_failed_imports=False,
)
source_variant = 'cutpaste-runinho-10d8bf71-gde'
inference_only = True
benchmark_eval_only = True
model = dict(community_gde=True, backbone=dict(pretrained=False))

pipeline = [dict(type='CutPasteCommunityInput', size=256), dict(type='PackADInputs')]
train_dataloader = dict(
    batch_size=64, num_workers=0, persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        _delete_=True, type='CutPasteCommunityMVTec', data_root='data/mvtec_ad',
        split='train', cls_names=['bottle'], pipeline=pipeline,
    ),
)
test_dataloader = dict(
    batch_size=64, num_workers=0, persistent_workers=False,
    dataset=dict(type='CutPasteCommunityMVTec', pipeline=pipeline),
)
val_dataloader = test_dataloader
test_evaluator = [dict(type='AnomalyDetectionMetric', metrics=['image_auroc'])]
val_evaluator = test_evaluator

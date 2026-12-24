"""Anomalib WRN-pool4 DFM classification with fitted PCA and Gaussian state."""
_base_ = ['./dfm_256_mvtec_strict.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.transforms.tensor_preprocess'],
    allow_failed_imports=False,
)
source_variant = 'dfm-anomalib-4f6af1ac-wrn-pool4-nll'
model = dict(score_type='nll')
default_hooks = dict(checkpoint=dict(type='SafeLoggingCheckpointHook', interval=1))

pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='TensorResizeNormalizeAD', size=256, mean=(0.485, 0.456, 0.406),
         std=(0.229, 0.224, 0.225)),
    dict(type='PackADInputs'),
]
train_dataloader = dict(dataset=dict(cls_names=['bottle'], multi_class=False, pipeline=pipeline))
test_dataloader = dict(dataset=dict(cls_names=['bottle'], multi_class=False, pipeline=pipeline))
test_evaluator = dict(type='AnomalyDetectionMetric', metrics=['image_auroc', 'image_ap', 'image_f1max'])

# Fitting uses one pass through the normal training cohort.
val_cfg = None
val_dataloader = None
val_evaluator = None

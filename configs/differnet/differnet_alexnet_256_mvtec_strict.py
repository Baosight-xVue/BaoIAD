# DifferNet with AlexNet backbone, aligned with original paper (WACV 2021)
# Paper: "Same Same But DifferNet: Semi-Supervised Defect Detection with Normalizing Flows"
# Key: multi-scale input (448/224/112), 64 test-time rotations, MSE scoring
# Reference img_AUROC: 94.9% (MVTec AD) — image-level only method
_base_ = ['../_base_/default_runtime.py']

data_root = 'data/mvtec_ad'
img_size = 448  # Original DifferNet uses 448x448

# DifferNet uses multi-scale internally (resizes to 448/224/112)
# Pipeline handles initial resize and normalization
legacy_pipeline = [
    dict(type='LoadImage'),
    dict(type='LoadMask'),
    dict(type='ResizeAD', size=img_size),
    dict(type='NormalizeAD'),
    dict(type='PackADInputs'),
]
train_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask'),
    dict(type='ResizeAD', size=img_size, backend='pillow', official_pil=True),
    dict(type='DifferNetViews', num_views=4),
    dict(type='PackADInputs'),
]
test_pipeline = train_pipeline[:3] + [dict(type='DifferNetViews', num_views=64, fixed=True)] + train_pipeline[4:]

train_dataloader = dict(batch_size=24, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='MVTecADDataset', data_root=data_root, split='train',
                 cls_names=['bottle'], pipeline=train_pipeline))
test_dataloader = dict(batch_size=1, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='MVTecADDataset', data_root=data_root, split='test',
                 cls_names=['bottle'], pipeline=test_pipeline))
val_dataloader = dict(test_dataloader)
val_dataloader['dataset'] = dict(test_dataloader['dataset'])
val_dataloader['dataset']['pipeline'] = train_pipeline[:3] + [
    dict(type='DifferNetViews', num_views=64),
] + train_pipeline[4:]
val_dataloader['sampler'] = dict(type='DefaultSampler', shuffle=True)
test_evaluator = dict(metrics=[dict(type='AnomalyDetectionMetric')])
val_evaluator = test_evaluator
benchmark_result_selector = dict(mode='last')
benchmark_preserve_checkpoint_hooks = True
default_hooks = dict(checkpoint=dict(interval=-1, save_last=True))

model = dict(
    type='DifferNetDetector',
    backbone='alexnet',
    data_preprocessor=dict(type='mmengine.model.BaseDataPreprocessor'),
    n_coupling_blocks=8,
    clamp=3.0,  # original paper's clamp_alpha
    multi_scale=True,
    n_transforms=64,
    author_feature_pyramid=True,
    n_train_transforms=4,
    colorjitter_brightness=0.0,  # original: no color jitter
    colorjitter_contrast=0.0,
    colorjitter_saturation=0.0,
    scales=((448, 448), (224, 224), (112, 112)),
)

# Original: Adam, lr=2e-4, betas=(0.8, 0.8), eps=1e-4, weight_decay=1e-5, constant LR, 192 epochs
optim_wrapper = dict(
    optimizer=dict(type='Adam', lr=2e-4, betas=(0.8, 0.8), eps=1e-4, weight_decay=1e-5),
)
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=192, val_interval=8)
val_cfg = dict()
test_cfg = dict(type='ADTestLoop')

"""Fit and score one MVTec category with Anomalib PaDiM 0cc8e633."""
_base_ = ['./padim_wrn50_256_mvtec_strict.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.transforms.tensor_preprocess'],
    allow_failed_imports=False,
)
source_variant = 'padim-anomalib-0cc8e633-resnet18'
model = dict(
    backbone=dict(model_name='resnet18.a1_in1k', allow_legacy_fallback=False),
    d_reduced=100,
    anomalib_fit=True,
)
tensor_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(
        type='TensorResizeNormalizeAD', size=256, mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    dict(type='PackADInputs'),
]
train_dataloader = dict(sampler=dict(shuffle=False),
                        dataset=dict(multi_class=False, pipeline=tensor_pipeline))
test_dataloader = dict(dataset=dict(multi_class=False, pipeline=tensor_pipeline))
val_cfg = None
val_dataloader = None
val_evaluator = None
default_hooks = dict(checkpoint=dict(type='SafeLoggingCheckpointHook', interval=1, save_last=True))

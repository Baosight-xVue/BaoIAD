"""Run-0 inference with the released ICPR 2024 SuperSimpleNet checkpoint."""
_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/datasets/mvtec_ad.py',
    '../_base_/backbones/wide_resnet50_raw.py',
]

source_variant = 'supersimplenet-icpr-60d1e742'
inference_only = True
benchmark_eval_only = True
benchmark_multi_class = False
custom_hooks = []
model = dict(
    type='SuperSimpleNetReleaseDetector', variant='icpr', category='carpet',
    release_checkpoint='', backbone={{_base_.backbone}},
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
release_pipeline = [
    dict(type='LoadImage'),
    dict(type='LoadMask', to_binary=False),
    dict(type='ResizeAD', size=256, backend='cv2'),
    dict(type='SuperSimpleNetReleaseNormalize'),
    dict(type='PackADInputs'),
]
test_dataloader = dict(
    batch_size=8,
    dataset=dict(cls_names=['carpet'], multi_class=False, pipeline=release_pipeline),
)
# The normal entry point uses BaoIAD's common evaluator, including generic
# AUPRO@0.30. A separate config preserves the historical author protocol.
test_evaluator = dict(type='AnomalyDetectionMetric')
train_dataloader = None
val_dataloader = None
val_cfg = None
val_evaluator = None

"""DFKDE image scoring under the pinned Anomalib tensor input protocol."""
_base_ = ['./dfkde_256_mvtec_strict.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.transforms.tensor_preprocess'],
    allow_failed_imports=False,
)
source_variant = 'dfkde-anomalib-4f6af1ac-resnet18'
model = dict(backbone=dict(model_name='resnet18.a1_in1k', allow_legacy_fallback=False))
benchmark_test_after_train = True
benchmark_result_selector = dict(mode='last')
default_hooks = dict(checkpoint=dict(
    type='SafeLoggingCheckpointHook', interval=-1, save_last=True,
))
tensor_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='TensorResizeNormalizeAD', size=256, mean=(0.485, 0.456, 0.406),
         std=(0.229, 0.224, 0.225)),
    dict(type='PackADInputs'),
]
train_dataloader = dict(dataset=dict(multi_class=False, pipeline=tensor_pipeline))
test_dataloader = dict(dataset=dict(multi_class=False, pipeline=tensor_pipeline))
val_cfg = None
val_dataloader = None
val_evaluator = None
test_evaluator = [dict(type='AnomalyDetectionMetric', metrics=['image_auroc'])]

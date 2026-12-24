"""Inference with the fitted EfficientAD-S state and frozen quantiles."""
_base_ = ['../_base_/default_runtime.py']

source_variant = 'efficientad-s-70k-anomalib-inference'
inference_only = True
data_root = 'data/mvtec_ad'
model = dict(
    type='EfficientADCalibratedDetector',
    calibrated_checkpoint='',
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [
    dict(type='LoadImage'),
    dict(type='LoadMask'),
    dict(type='ResizeAD', size=256, backend='pillow', official_pil=True,
         mask_interpolation='nearest'),
    dict(type='NormalizeAD', mean=(0, 0, 0), std=(255, 255, 255)),
    dict(type='PackADInputs'),
]
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='MVTecADDataset', data_root=data_root, split='test',
                 cls_names=['carpet'], pipeline=test_pipeline),
)
test_evaluator = dict(type='AnomalyDetectionMetric')
val_cfg = None
custom_hooks = []

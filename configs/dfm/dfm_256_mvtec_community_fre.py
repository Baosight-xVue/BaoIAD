"""Anomalib WRN-pool4 FRE inference with a pre-fitted class PCA state."""
_base_ = ['./dfm_256_mvtec_strict.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.transforms.tensor_preprocess'],
    allow_failed_imports=False,
)
source_variant = 'dfm-anomalib-4f6af1ac-wrn-pool4-fre'
inference_only = True
benchmark_eval_only = True
model = dict(
    _delete_=True, type='DFMCommunityFREDetector', pca_checkpoint='',
    backbone=dict(
        type='TIMMBackbone', model_name='wide_resnet50_2.tv_in1k', pretrained=True,
        features_only=True, frozen=True,
    ),
    layer='layer3', pooling_kernel_size=4, pca_level=0.97,
)
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='TensorResizeNormalizeAD', size=256, mean=(0.485, 0.456, 0.406),
         std=(0.229, 0.224, 0.225)),
    dict(type='PackADInputs'),
]
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

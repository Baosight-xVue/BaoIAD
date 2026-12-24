"""PyramidFlow strict official-alignment config for the published ResNet-18 variant.

Reference freeze:
- CVPR 2023 paper + supplementary material
- Recovered author source at c463b1cb0c2b084cdbae290234e3f8657298e981
"""
_base_ = [
    '../_base_/default_runtime.py',
]

randomness = dict(seed=0, deterministic=True)
custom_hooks = [dict(type='PyramidFlowAuthorLoaderHook'), dict(type='PyramidFlowAuthorTemplateHook')]
default_hooks = dict(checkpoint=dict(type='PyramidFlowAuthorCheckpointHook', interval=-1, save_last=False))

data_root = 'data/mvtec_ad'
img_size = 1024
benchmark_multi_class = False
benchmark_keep_dataloader_workers = True
benchmark_result_selector = dict(mode='pyramidflow_author')
benchmark_keep_checkpoint_hooks = True
# Run all 15 MVTec categories, but report the paper-compatible 12-class mean.
benchmark_summary_categories = [
    'bottle', 'cable', 'capsule', 'carpet', 'hazelnut', 'leather',
    'pill', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
]
benchmark_category_cfg_options = {
    category: [
        f'model.num_level={8 if category in ("metal_nut", "carpet", "transistor") else 2 if category == "screw" else 4}',
        f'model.vn_dims={"[0,2,3]" if category in ("carpet", "grid", "bottle", "transistor") else "[0,1]"}',
    ]
    for category in (
        'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
        'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    )
}

legacy_pipeline = [
    dict(type='LoadImage'),
    dict(type='LoadMask'),
    dict(type='ResizeAD', size=img_size),
    dict(type='NormalizeAD'),
    dict(type='PackADInputs'),
]

test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='PyramidFlowAuthorInput', image_size=img_size),
    dict(type='PackADInputs'),
]
train_pipeline = test_pipeline[:2] + [
    dict(type='PyramidFlowAuthorInput', image_size=img_size, train=True),
] + test_pipeline[3:]

train_dataloader = dict(
    batch_size=2,
    num_workers=1,
    persistent_workers=True,
    pin_memory=True,
    drop_last=True,
    sampler=dict(type='PyramidFlowAuthorSampler'),
    dataset=dict(
        type='MVTecADDataset',
        data_root=data_root,
        split='train',
        cls_names=['bottle'],
        multi_class=False,
        pipeline=train_pipeline,
    ),
)

test_dataloader = dict(
    batch_size=4,
    num_workers=1,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='MVTecADDataset',
        data_root=data_root,
        split='test',
        cls_names=['bottle'],
        multi_class=False,
        pipeline=test_pipeline,
    ),
)

val_dataloader = test_dataloader
test_evaluator = dict(
    type='PyramidFlowAuthorMetric',
)
val_evaluator = test_evaluator

model = dict(
    type='PyramidFlowDetector',
    encoder='resnet18',
    channel=64,
    num_level=4,
    num_stack=4,
    ksize=7,
    vn_dims=(0, 2, 3),
    save_memory=True,
    pyramid_downsample_mode='maxpool',
    predict_resize_to_input=False,
    template_pipeline=test_pipeline,
    sort_template_by_path=True,
    persistent_template_loader=True,
    image_score_mode='max',
    train_encoder_batchnorm=True,
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)

optim_wrapper = dict(
    optimizer=dict(type='Adam', lr=2e-4, eps=1e-4, betas=(0.5, 0.9), weight_decay=1e-5),
    clip_grad=dict(max_norm=1.0),
)

param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=15, val_interval=1)
val_cfg = dict(type='ADValLoop')
test_cfg = dict(type='ADTestLoop')

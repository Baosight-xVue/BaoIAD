"""Actual SuperADD export: memory-bank fitting on frozen DINOv3 features."""
_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-super-add"
data_root = (
    "{{$BAOIAD_DATA_ROOT:./data}}/mvtec_ad"
)
pipeline = [
    dict(type="LoadImage", to_rgb=True),
    dict(type="LoadMask"),
    dict(type="NormalizeAD"),
    dict(type="PackADInputs"),
]
model = dict(
    type="SuperADDDetector",
    backbone="vit_huge_plus_patch16_dinov3",
    layers=[7, 15, 23, 31],
    patch_size=448,
    patch_overlap=16,
    max_database_size=100000,
    subsampling_iterations=100,
    gaussian_blur_sigma=4.0,
    score_quantile=1e-3,
)
train_cfg = dict(type="Anomalib14FitLoop")
runner_type = "Anomalib14FitRunner"
optim_wrapper = None
param_scheduler = None
custom_hooks = []
default_hooks = dict(runtime_info=None, logger=None, checkpoint=None, timer=None, param_scheduler=None, sampler_seed=None)
randomness = dict(seed=42, deterministic=True)
protocol = dict(
    identity="SuperADD",
    upstream="0cc8e6331a2a667fdb286b981d335393dc846383",
    normalization="ImageNet statistics on the original 0..255 RGB scale",
    requires_original_resolution=True,
    native_input_geometry="carpet 1024x1024; patch448 overlap16",
    formal_unit_limit=1,
    identity_note="Use actual torch_model and source protocol, not misleading image/__init__.py supervised description",
)
train_dataloader = dict(
    batch_size=1,
    dataset=dict(data_root=data_root, cls_names=["carpet"], multi_class=False, pipeline=pipeline),
)
test_dataloader = dict(
    batch_size=1,
    dataset=dict(data_root=data_root, cls_names=["carpet"], multi_class=False, pipeline=pipeline),
)
val_dataloader = None
val_evaluator = None
val_cfg = None

"""RAD shared carpet/grid normal-bank configuration."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]

custom_imports = dict(
    imports=["baoiad.registration", "baoiad.anomalib14"],
    allow_failed_imports=False,
)

data_root = (
    "{{$BAOIAD_DATA_ROOT:./data}}/mvtec_ad"
)
categories = ("carpet", "grid")
pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=512, backend="pillow"),
    dict(type="CenterCrop", size=448),
    dict(type="NormalizeAD"),
    dict(type="PackADInputs"),
]

model = dict(
    type="RADDetector",
    backbone="vit_base_patch16_dinov3",
    pre_trained=True,
    layers=[3, 6, 9, 11],
    k_image=150,
    use_positional_bank=True,
    pos_radius=1,
    max_ratio=0.01,
    layer_weights=None,
    bank_dtype=None,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="MVTecADDataset",
        data_root=data_root,
        cls_names=list(categories),
        multi_class=True,
        split="train",
        pipeline=pipeline,
    ),
)
test_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="MVTecADDataset",
        data_root=data_root,
        cls_names=list(categories),
        multi_class=True,
        split="test",
        pipeline=pipeline,
    ),
)
train_cfg = dict(type="Anomalib14FitLoop")
runner_type = "Anomalib14FitRunner"
optim_wrapper = None
param_scheduler = None
custom_hooks = []
default_hooks = dict(
    runtime_info=None,
    logger=None,
    checkpoint=None,
    timer=None,
    param_scheduler=None,
    sampler_seed=None,
)
randomness = dict(seed=42, deterministic=True)
protocol = dict(
    identity="RAD",
    upstream="0cc8e6331a2a667fdb286b981d335393dc846383",
    categories=list(categories),
    resize=512,
    center_crop=448,
    normalization="ImageNet",
    normal_reference_count=544,
    test_count=195,
    formal_unit_limit=1,
    license_note=(
        "Author code is noncommercial; this config uses the optional Apache Anomalib "
        "implementation and vendors no author code."
    ),
)
val_dataloader = None
val_evaluator = None
val_cfg = None
test_cfg = dict(type="ADTestLoop")

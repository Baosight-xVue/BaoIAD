"""Feature reconstruction error with PCA on ResNet-50 layer 2 features."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration"], allow_failed_imports=False)
runner_type = "StatisticalFitRunner"
model = dict(
    type="FREPCADetector",
    backbone="resnet50.a1_in1k",
    layer="layer2",
    retained_variance=0.995,
    pretrained=True,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
train_cfg = dict(type="StatisticalFitLoop")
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
    identity="FRE-PCA",
    fit_passes=1,
    gradient_steps=0,
    resize=256,
    normalization="ImageNet",
    backbone="resnet50.a1_in1k",
    layer="layer2 via timm features_only out_indices=(2,)",
    pooling="none",
    observation="one flattened full feature tensor per normal image",
    retained_variance=0.995,
    selection="none",
)
train_dataloader = dict(
    batch_size=4,
    sampler=dict(type="DefaultSampler", shuffle=False, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
test_dataloader = dict(
    batch_size=4,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
val_dataloader = None
val_evaluator = None
val_cfg = None
pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=256),
    dict(type="NormalizeAD"),
    dict(type="PackADInputs"),
]
train_dataloader["dataset"]["pipeline"] = pipeline
test_dataloader["dataset"]["pipeline"] = pipeline
benchmark_train_script = "tools/fit.py"

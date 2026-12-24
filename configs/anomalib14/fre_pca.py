"""Declared paper-shaped FRE PCA protocol; carpet, seed42.

This is not the 220-epoch Anomalib tied-autoencoder variant and is not claimed
to reproduce published numbers exactly.
"""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(
    imports=[
        "baoiad.registration",
        "baoiad.anomalib14",
        "baoiad.models.detectors.anomalib14_fre_pca",
    ],
    allow_failed_imports=False,
)
runner_type = "Anomalib14FitRunner"
model = dict(
    type="PaperShapedFREPCADetector",
    backbone="resnet50.a1_in1k",
    layer="layer2",
    retained_variance=0.995,
    pretrained=True,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
train_cfg = dict(type="Anomalib14FitLoop")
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
    identity="FRE-paper-shaped-declared-PCA",
    claim_ceiling="paper-shaped declared protocol; not exact published-number reproduction",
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
    formal_unit_limit=1,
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

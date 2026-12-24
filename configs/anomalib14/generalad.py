"""GeneralAD carpet/seed42 unit using the pinned Anomalib port defaults."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-generalad"
budget_source = "pinned-generalad-lightning-default-160-epochs"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="RESOLVED_EXACT_ANOMALIB14_PREPROCESS",
    transform="Anomalib14Preprocess",
    method="generalad",
)
img_size = 518
pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="Anomalib14Preprocess", method="generalad"),
    dict(type="PackADInputs"),
]
model = dict(
    type="GeneralADDetector",
    backbone="vit_large_patch14_dinov2.lvd142m",
    layers=(24,),
    hidden_dim=2048,
    image_size=(img_size, img_size),
    fake_feature_type="random",
    pre_trained=True,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
train_dataloader = dict(batch_size=8, sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
test_dataloader = dict(batch_size=8, sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
val_dataloader = None
optim_wrapper = dict(optimizer=dict(type="AdamW", lr=5e-4, weight_decay=1e-5))
param_scheduler = [dict(type="CosineAnnealingLR", T_max=160, eta_min=1e-4, by_epoch=True)]
train_cfg = dict(by_epoch=True, max_epochs=160)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

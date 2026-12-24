"""STFPM carpet/seed42 single-unit configuration (Anomalib 0cc8e633)."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "author-aligned-resnet18-tv-in1k-via-anomalib-0cc8e633"
budget_source = "pinned-examples-config-stfpm-100-epochs"
benchmark_result_selector = dict(mode="last")

model = dict(
    type="STFPMDetector",
    backbone="resnet18.tv_in1k",
    layers=("layer1", "layer2", "layer3"),
    lr=0.4,
    momentum=0.9,
    weight_decay=1e-4,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)

train_dataloader = dict(
    batch_size=32,
    sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
test_dataloader = dict(
    batch_size=32,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
val_dataloader = None

optim_wrapper = dict(
    optimizer=dict(type="SGD", lr=0.4, momentum=0.9, dampening=0.0, weight_decay=1e-4)
)
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=100)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

"""FRE carpet/seed42 single-unit configuration (Anomalib 0cc8e633)."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-fre"
budget_source = "pinned-examples-config-fre-220-epochs"
benchmark_result_selector = dict(mode="last")

model = dict(
    type="FREDetector",
    backbone="resnet50",
    layer="layer3",
    input_dim=65536,
    latent_dim=220,
    pre_trained=True,
    pooling_kernel_size=2,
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

optim_wrapper = dict(optimizer=dict(type="Adam", lr=1e-3))
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=220)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

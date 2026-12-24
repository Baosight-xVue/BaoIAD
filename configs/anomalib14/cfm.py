"""CFM bagel/seed42 build config; launch requires a real RGB+3D data path."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_3d_ad.py"]
custom_imports = dict(
    imports=["baoiad.registration", "baoiad.models.detectors.anomalib14_special"],
    allow_failed_imports=False,
)
source_variant = "anomalib-0cc8e633-cfm"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="BLOCKED_PENDING_RGB_PLUS_ORGANIZED_POINT_CLOUD_PIPELINE",
    reason=(
        "Bao MVTec3DDataset and PackADInputs are RGB-only; CFM requires a paired "
        "point_cloud/depth_map tensor with three XYZ channels."
    ),
    no_rgb_only_substitution=True,
    pointmae_weights_required=True,
)

model = dict(
    type="CFMDetector",
    rgb_backbone="vit_base_patch8_224.dino",
    group_size=128,
    num_group=1024,
    pointmae_weights=None,
    lr=1e-4,
    data_preprocessor=dict(type="mmengine.model.BaseDataPreprocessor"),
)
train_dataloader = dict(
    batch_size=8,
    sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["bagel"], multi_class=False),
)
test_dataloader = dict(
    batch_size=8,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["bagel"], multi_class=False),
)
val_dataloader = None
optim_wrapper = dict(optimizer=dict(type="Adam", lr=1e-4))
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=100)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

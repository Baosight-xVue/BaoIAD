"""CS-Flow carpet/seed42 single-unit configuration (Anomalib 0cc8e633)."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-csflow"
budget_source = "pinned-examples-config-csflow-240-epochs"
benchmark_result_selector = dict(mode="last")

model = dict(
    type="CSFlowDetector",
    input_size=(256, 256),
    cross_conv_hidden_channels=1024,
    n_coupling_blocks=4,
    clamp=3,
    num_channels=3,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)

train_dataloader = dict(
    batch_size=16,
    sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
test_dataloader = dict(
    batch_size=16,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
val_dataloader = None

optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0),
    optimizer=dict(
        type="Adam",
        lr=2e-4,
        eps=1e-4,
        weight_decay=1e-5,
        betas=(0.5, 0.9),
    ),
)
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=240)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

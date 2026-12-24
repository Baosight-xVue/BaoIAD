"""Tiny CPU-only GANomaly demo config used by quick_demo.py.

This is a smoke-test protocol on generated images, not a benchmark protocol.
"""

_base_ = ["../../configs/_base_/default_runtime.py"]

data_root = "data/mvtec_ad"
image_size = 32

pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="GanomalyAuthorInput", image_size=image_size),
    dict(type="PackADInputs"),
]

model = dict(
    type="GanomalyDetector",
    strict=True,
    input_size=(image_size, image_size),
    num_input_channels=3,
    n_features=4,
    latent_vec_size=8,
    extra_layers=0,
    add_final_conv_layer=True,
    input_padding=1,
    # Use stable eval-mode BN so native and exported CPU artifacts share one
    # inference contract. This is a deployment smoke, not the author protocol.
    author_batchnorm_eval=False,
    wadv=1,
    wcon=50,
    wenc=1,
)

dataset = dict(
    type="MVTecADDataset",
    data_root=data_root,
    cls_names=["bottle"],
    pipeline=pipeline,
)

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    drop_last=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(**dataset, split="train"),
)
test_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(**dataset, split="test"),
)
val_dataloader = None

image_metric = dict(
    type="AnomalyDetectionMetric",
    metrics=["image_auroc", "image_ap"],
    normalize_image_scores="torch_float32",
)
val_evaluator = None
test_evaluator = dict(metrics=[image_metric])

optim_wrapper = dict(
    constructor="GanomalyOptimWrapperConstructor",
    generator=dict(optimizer=dict(type="Adam", lr=2e-4, betas=(0.5, 0.999))),
    discriminator=dict(optimizer=dict(type="Adam", lr=2e-4, betas=(0.5, 0.999))),
)

train_cfg = dict(by_epoch=True, max_epochs=1, val_interval=2)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
param_scheduler = []
custom_hooks = []
default_hooks = dict(
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=1),
    visualization=dict(type="ADVisualizationHook", enable=False),
)
randomness = dict(seed=0, deterministic=True)

"""AnomalyVFM zero-shot carpet/seed42 unit with pinned local-weight gate."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(
    imports=["baoiad.registration", "baoiad.models.detectors.anomalib14_special"],
    allow_failed_imports=False,
)
source_variant = "anomalib-0cc8e633-anomalyvfm-radio"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="BLOCKED_PENDING_COMPLETE_PINNED_WEIGHTS",
    repository="MaticFuc/anomalyvfm_radio",
    revision="17654e763c8fae5ae1c44e2ec421a427783d6196",
    filename="model.safetensors",
    partial_downloads_are_not_valid=True,
)

pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=768, backend="pillow"),
    dict(type="ScaleNormalizeAD", keys=("img",)),
    dict(type="PackADInputs"),
]
model = dict(
    type="AnomalyVFMDetector",
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
train_dataloader = None
test_dataloader = dict(
    batch_size=1,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline),
)
val_dataloader = None
optim_wrapper = None
param_scheduler = None
train_cfg = None
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

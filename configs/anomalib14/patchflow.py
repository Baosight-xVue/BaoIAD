"""PatchFlow carpet/seed42 unit using its 768px CNN protocol."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-patchflow-efficientnet-b5"
budget_source = "pinned-examples-config-patchflow-efficientnet-200-epochs"
benchmark_result_selector = dict(mode="last")
img_size = 768
pipeline = [dict(type="LoadImage", backend="pil"), dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=img_size), dict(type="NormalizeAD"), dict(type="PackADInputs")]
model = dict(type="PatchFlowDetector", input_size=(img_size, img_size), backbone="tf_efficientnet_b5",
    pre_trained=True, flow_steps=1, flow_feature_dim=128, num_scales=3, patch_size=3,
    flow_hidden_dim=128, data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"))
train_dataloader = dict(batch_size=4, sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
test_dataloader = dict(batch_size=4, sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
val_dataloader = None
optim_wrapper = dict(optimizer=dict(type="Adam", lr=1e-3, weight_decay=1e-4))
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=200)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

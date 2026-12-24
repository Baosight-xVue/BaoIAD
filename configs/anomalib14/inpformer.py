"""INP-Former carpet/seed42 unit with the pinned 448-to-392 protocol."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-inpformer-8-prototype-port-author-training-budget"
paper_variant_difference = "Fixed eight-prototype port; paper and author single-class source use six."
budget_source = "author-single-class-200epochs-b16-drop-last"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(expected_carpet_train_samples=280, total_iters=3400, require_runtime_count_match=True)
pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=448),
    dict(type="CenterCrop", size=392),
    dict(type="NormalizeAD"),
    dict(type="PackADInputs"),
]
model = dict(type="InpFormerDetector", encoder_name="vit_base_patch14_reg4_dinov2", inp_num=8,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"))
train_dataloader = dict(batch_size=16, drop_last=True, sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
test_dataloader = dict(batch_size=32, sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
val_dataloader = None
optim_wrapper = dict(clip_grad=dict(max_norm=0.1), optimizer=dict(type="StableAdamW", lr=1e-3,
    betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=True, eps=1e-10))
param_scheduler = [dict(type="WarmCosineLR", total_iters=3400, final_value=1e-4,
    warmup_iters=100, by_epoch=False)]
train_cfg = dict(by_epoch=True, max_epochs=200)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

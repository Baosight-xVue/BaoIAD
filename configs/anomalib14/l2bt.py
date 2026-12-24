"""L2BT carpet/seed42 unit using the pinned Anomalib14 224px variant."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-l2bt-224px-lr1e-4"
paper_variant_difference = "original-paper-1036px-lr1e-3-is-a-distinct-protocol"
budget_source = "paper-and-author-50epochs-author-batch4;fixed-224px-port"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="RESOLVED_EXACT_ANOMALIB14_PREPROCESS",
    transform="Anomalib14Preprocess",
    method="l2bt",
)
pipeline = [dict(type="LoadImage", backend="pil"), dict(type="LoadMask", backend="pil"),
    dict(type="Anomalib14Preprocess", method="l2bt"), dict(type="PackADInputs")]
model = dict(type="L2BTDetector", layers=(7, 11), topk_ratio=0.001,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"))
train_dataloader = dict(batch_size=4, sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
test_dataloader = dict(batch_size=32, sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False, pipeline=pipeline))
val_dataloader = None
optim_wrapper = dict(optimizer=dict(type="Adam", lr=1e-4))
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=50)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

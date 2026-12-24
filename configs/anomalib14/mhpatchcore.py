"""MH-PatchCore: full three-pass normal-only fit; carpet, seed42."""
_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(imports=["baoiad.registration", "baoiad.anomalib14"], allow_failed_imports=False)
model = dict(type="MHPatchCoreDetector", backbone="wide_resnet50_2.tv2_in1k")
train_cfg = dict(type="Anomalib14FitLoop")
optim_wrapper = None
param_scheduler = None
custom_hooks = []
default_hooks = dict(runtime_info=None, logger=None, checkpoint=None, timer=None, param_scheduler=None, sampler_seed=None)
randomness = dict(seed=42, deterministic=True)
protocol = dict(identity="MH-PatchCore", upstream="0cc8e6331a2a667fdb286b981d335393dc846383", fit_passes=3, resize=256, center_crop=224, normalization="ImageNet", checkpoint_policy="pass-boundary only", formal_unit_limit=1)
train_dataloader = dict(dataset=dict(cls_names=["carpet"], multi_class=False))
test_dataloader = dict(dataset=dict(cls_names=["carpet"], multi_class=False))
val_dataloader = None
val_evaluator = None
val_cfg = None

# Apply the method's real resize/crop/normalization to images and masks together.
pipeline = [dict(type="LoadImage", backend="pil"), dict(type="LoadMask", backend="pil"), dict(type="ResizeAD", size=256), dict(type="CenterCrop", size=224), dict(type="NormalizeAD"), dict(type="PackADInputs")]
train_dataloader["dataset"]["pipeline"] = pipeline
test_dataloader["dataset"]["pipeline"] = pipeline
runner_type = "Anomalib14FitRunner"

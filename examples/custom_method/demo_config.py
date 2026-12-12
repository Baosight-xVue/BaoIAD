"""CPU-only custom method example using BaoIAD's standard test runner."""

default_scope = "baoiad"

custom_imports = dict(
    imports=["baoiad.registration", "examples.custom_method.reference_color"],
    allow_failed_imports=False,
)

work_dir = "work_dirs/custom_method_demo"
demo_data_root = "examples/custom_method/demo_data"
demo_output_dir = f"{work_dir}/predictions"

model = dict(
    type="ReferenceColorDetector",
    reference_rgb=(128.0, 128.0, 128.0),
    input_scale=255.0,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)

test_pipeline = [
    dict(type="LoadImage", backend="cv2"),
    dict(type="LoadMask", backend="cv2"),
    dict(type="ResizeAD", size=64, backend="cv2"),
    dict(type="PackADInputs"),
]

test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="MVTecADDataset",
        data_root=demo_data_root,
        split="test",
        cls_names=["widget"],
        multi_class=False,
        pipeline=test_pipeline,
    ),
)

test_cfg = dict(type="ADTestLoop")
test_evaluator = [
    dict(type="AnomalyDetectionMetric", metrics=["image_auroc", "pixel_auroc"]),
    dict(type="CustomMethodDemoWriter", output_dir=demo_output_dir),
]

train_dataloader = None
train_cfg = None
train_evaluator = None
val_dataloader = None
val_cfg = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=1),
)
custom_hooks = []
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="gloo"),
)
log_processor = dict(by_epoch=False)
log_level = "INFO"
launcher = "none"
randomness = dict(seed=0, deterministic=True)
load_from = None
resume = False

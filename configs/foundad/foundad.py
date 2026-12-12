"""FoundAD with one normal image each from carpet and grid."""

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]

custom_imports = dict(imports=["baoiad.registration"], allow_failed_imports=False)

data_root = (
    "{{$BAOIAD_DATA_ROOT:./data}}/mvtec_ad"
)
fewshot_manifest = (
    "{{$BAOIAD_ARTIFACT_ROOT:./artifacts}}/"
    "manifests/foundad_carpet_grid_1shot.json"
)
fewshot_categories = ("carpet", "grid")
shots_per_category = 1
source_variant = "anomalib-0cc8e633-foundad-fewshot"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    manifest=fewshot_manifest,
    categories=fewshot_categories,
    shots_per_category=shots_per_category,
    no_test_selection=True,
    original_author_epochs=4000,
    pinned_anomalib_epochs=2000,
)

img_size = 518
pipeline = [
    dict(type="LoadImage", backend="pil"),
    dict(type="LoadMask", backend="pil"),
    dict(type="ResizeAD", size=img_size, backend="pillow"),
    dict(type="CenterCrop", size=img_size),
    dict(type="NormalizeAD"),
    dict(type="PackADInputs"),
]

model = dict(
    type="FoundADDetector",
    encoder_name="dinov2_vit_base_14",
    pred_depth=6,
    pred_emb_dim=384,
    n_layer=3,
    top_k=10,
    dropout=0.2,
    feat_normed=False,
    use_pos_embed=False,
    image_size=img_size,
    lr=1e-3,
    weight_decay=1e-4,
    color_jitter=0.5,
    use_few_shot_augmentation=True,
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(
        type="FoundADFewShotDataset",
        data_root=data_root,
        manifest_path=fewshot_manifest,
        shots_per_category=shots_per_category,
        required_categories=fewshot_categories,
        cls_names=list(fewshot_categories),
        multi_class=True,
        split="train",
        pipeline=pipeline,
    ),
)
test_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="MVTecADDataset",
        data_root=data_root,
        cls_names=list(fewshot_categories),
        multi_class=True,
        split="test",
        pipeline=pipeline,
    ),
)
val_dataloader = None
val_evaluator = None
optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=1e-3, weight_decay=1e-4),
)
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=2000)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)
benchmark_test_after_train = True

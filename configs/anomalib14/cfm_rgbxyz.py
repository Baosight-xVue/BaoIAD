"""Native paired RGB/organized-XYZ CFM bagel protocol."""

_project_root = "{{$BAOIAD_ARTIFACT_ROOT:./artifacts}}"
_pointmae = _project_root + "/assets/pointmae/pretrain.pth"
_dino_b8 = (
    _project_root + "/assets/hf/timm/vit_base_patch8_224.dino/"
    "0d725ac467f73fd42e16bc0c86446db2d689d702/model.safetensors"
)

_base_ = ["../_base_/default_runtime.py"]
custom_imports = dict(
    imports=[
        "baoiad.registration",
        "baoiad.anomalib14",
        "baoiad.datasets.anomalib14_rgbxyz",
    ],
    allow_failed_imports=False,
)
source_variant = "anomalib-0cc8e633-cfm-native-rgb-organized-xyz"
budget_source = "pinned-anomalib-engine-default-100-epochs-cfm-readme-batch1"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="READY_AFTER_MACHINE65_REAL_DATA_ADMISSION_RECEIPT",
    required_admission_receipt="evidence/cfm-real-data-admission-v2/receipt.json",
    dataset_archive_sha256="5f6a09dfa2c4af94008a43b79d08bf5534e5946497cd816b14c8e783c92d713c",
    official_md5="d8bb2800fbf3ac88e798da6ae10dc819",
    synthetic_fixture_tests_are_contract_only=True,
    no_rgb_or_invented_depth_substitution=True,
)
frozen_assets = dict(
    pointmae=dict(
        path=str(_pointmae),
        sha256="27ded932bb0a2625d5a8eb006df199b2578598c774aee6d86b985300b6a5fd20",
        receipt="assets/receipts/pointmae-parallel.json",
    ),
    dino_b8=dict(
        model_name="vit_base_patch8_224.dino",
        path=str(_dino_b8),
        sha256="01be14b99784a4c0970a5703214513588daf27014e908ac7ea08967b7bd80f5f",
        receipt="assets/receipts/dino-base8-parallel.json",
    ),
)

data_root = _project_root + "/assets/datasets/mvtec_3d_ad"
image_size = (224, 224)
pipeline = [
    dict(type="LoadCFMOrganizedRGBXYZ"),
    dict(type="ResizeCFMOrganizedRGBXYZ", size=image_size),
    dict(type="PackCFMOrganizedRGBXYZInputs"),
]

model = dict(
    type="CFMDetector",
    rgb_backbone="vit_base_patch8_224.dino",
    group_size=128,
    num_group=1024,
    pointmae_weights=str(_pointmae),
    lr=1e-4,
    data_preprocessor=dict(type="CFMPairedDataPreprocessor", require_batch_size_one=True),
)
train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True, seed=42),
    dataset=dict(
        type="CFMOrganizedRGBXYZDataset",
        data_root=data_root,
        split="train",
        category="bagel",
        pipeline=pipeline,
    ),
)
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type="CFMOrganizedRGBXYZDataset",
        data_root=data_root,
        split="test",
        category="bagel",
        pipeline=pipeline,
    ),
)
val_dataloader = None
optim_wrapper = dict(
    type="OptimWrapper",
    constructor="CFMMapperOptimWrapperConstructor",
    optimizer=dict(type="Adam", lr=1e-4),
)
param_scheduler = []
train_cfg = dict(by_epoch=True, max_epochs=100)
val_cfg = None
test_cfg = dict(type="ADTestLoop")
test_evaluator = dict(type="AnomalyDetectionMetric")
randomness = dict(seed=42, deterministic=True)

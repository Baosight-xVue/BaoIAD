"""AnoVL release MVTec scoring and per-category adaptation."""
_base_ = ['../_base_/default_runtime.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.models.detectors.anovl_author'],
    allow_failed_imports=False,
)
source_variant = 'anovl-3a70bfdae-mvtec'
inference_only = True
randomness = dict(seed=111, deterministic=False)
model = dict(
    type='AnoVLAuthorDetector', dataset='mvtec', seed=111,
    weights='pretrained/open_clip/vit_b_16_plus_240-laion400m_e32-699c4b84.pt',
)
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='AnoVLReleaseDataset', data_root='data/mvtec_ad', split='test',
        pipeline=[dict(type='AnoVLReleaseInput', dataset='mvtec'), dict(type='PackADInputs')],
    ),
)
test_cfg = dict(type='AnoVLReleaseTestLoop')
test_evaluator = dict(type='AnoVLAuthorMetric')
val_cfg = None
custom_hooks = []

"""Author RAD evaluation on one MVTec category using the shared 15-class bank."""

_base_ = ['../_base_/default_runtime.py', '../_base_/datasets/mvtec_ad.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.rad_author'])
author_source = 'third_party/RAD'
source_variant = 'rad-author-f6b6a1c-shared-mvtec15'
inference_only = True
benchmark_eval_only = True
model = dict(type='RADAuthorDetector', author_source=author_source, backbone_weights='',
             bank_path='', bank_receipt='', bank_receipt_sha256='')
test_dataloader = dict(
    batch_size=8,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(type='RADAuthorDataset', author_source=author_source, multi_class=False,
                 pipeline=[dict(type='RADAuthorInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='RADAuthorMetric', author_source=author_source)
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
custom_hooks = []
randomness = dict(seed=1, deterministic=True)

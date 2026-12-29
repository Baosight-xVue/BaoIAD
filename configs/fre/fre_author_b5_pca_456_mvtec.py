"""Published 456px EfficientNet-B5 FRE with a fitted PCA state per category."""

_base_ = ['../_base_/default_runtime.py', '../_base_/datasets/mvtec_ad.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.fre_author_pca'])
source_variant = 'fre-intellabs-8c64c857-b5-pca-456'
inference_only = True
benchmark_eval_only = True
model = dict(type='FREAuthorPCADetector', category='', backbone_weights='', pca_checkpoint='')
test_dataloader = dict(
    batch_size=64,
    batch_sampler=dict(type='FREAuthorPCABatchSampler'),
    dataset=dict(type='FREAuthorPCADataset', multi_class=False,
                 pipeline=[dict(type='FREAuthorPCAInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='FREAuthorPCAMetric')
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
custom_hooks = []

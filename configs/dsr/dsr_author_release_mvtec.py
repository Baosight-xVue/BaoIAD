"""Inference with the original DSR MVTec weights and deterministic cuDNN."""
_base_ = ['../_base_/default_runtime.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.models.detectors.dsr_author'],
    allow_failed_imports=False,
)
source_variant = 'dsr-author-672bfb81-deterministic'
inference_only = True
data_root = 'data/mvtec_ad'
test_dataloader = dict(
    batch_size=1,
    num_workers=0,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MVTecADDataset',
        data_root=data_root,
        split='test',
        cls_names=['bottle'],
        pipeline=[
            dict(type='DSRAuthorTestInput'),
            dict(type='PackADInputs'),
        ],
    ),
)
model = dict(type='DSRAuthorReleaseDetector')
test_evaluator = dict(type='AnomalyDetectionMetric')

val_cfg = None

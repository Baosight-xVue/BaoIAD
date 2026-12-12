# VisA evaluation config: inherits from ganomaly_256_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/ganomaly/ganomaly_256_visa.py \
#           --data_root data/visa --categories all --output runs/visa/ganomaly.json

_base_ = ['./ganomaly_256_mvtec_strict.py']

model = dict(author_batchnorm_eval=False)
custom_hooks = [dict(type='MemoryBankHook')]
default_hooks = dict(checkpoint=dict(type='CheckpointHook'))

# GANomaly is single-class: train per-category
benchmark_multi_class = False

# Preserve the existing VisA preprocessing and scoring protocol.
img_size = 256
pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='ResizeAD', size=img_size, keep_ratio=True, backend='pillow', official_pil=True),
    dict(type='CenterCrop', size=img_size),
    dict(type='NormalizeAD', mean=(127.5,) * 3, std=(127.5,) * 3),
    dict(type='PackADInputs'),
]
dataset = dict(type='VisADataset', data_root='data/visa', multi_class=True, pipeline=pipeline)
train_dataloader = dict(
    dataset=dataset, persistent_workers=True, sampler=dict(type='DefaultSampler', round_up=True),
)
test_dataloader = dict(
    dataset=dataset, persistent_workers=True, sampler=dict(type='DefaultSampler', round_up=True),
)
val_dataloader = test_dataloader

image_only_metric = dict(
    type='AnomalyDetectionMetric',
    metrics=['image_auroc', 'image_f1max', 'image_ap', 'image_fpr@95tpr'],
    normalize_image_scores=True,
)
val_evaluator = dict(metrics=[image_only_metric])
test_evaluator = dict(metrics=[image_only_metric])

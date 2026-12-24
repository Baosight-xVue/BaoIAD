# VisA evaluation config: inherits from cflow_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/cflow/cflow_visa.py \
#           --data_root data/visa --categories all --output runs/visa/cflow.json

_base_ = ['./cflow_mvtec_strict.py']

author_reference_seed_from_time = False

model = dict(backbone=dict(include_classifier=True), cohort_normalization=False, author_protocol=False)
default_hooks = dict(checkpoint=dict(_delete_=True, type='CheckpointHook', interval=10, max_keep_ckpts=3))
benchmark_preserve_checkpoint_hooks = False

# Benchmark mode: SC (per-category)
benchmark_multi_class = False

# Keep the existing VisA input and sampling policy.
def _pipeline(train):
    return [
        dict(type='LoadImage'),
        dict(type='LoadMask'),
        dict(type='CFlowOfficialTransform', default_size=256, size_map={}, train=train),
        dict(type='NormalizeAD'),
        dict(type='PackADInputs'),
    ]

dataset = dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None)
train_dataloader = dict(
    _delete_=True, batch_size=32, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(**dataset, split='train', pipeline=_pipeline(True)),
)
test_dataloader = dict(
    persistent_workers=True,
    dataset=dict(**dataset, pipeline=_pipeline(False)),
)
val_dataloader = test_dataloader
del _pipeline

val_evaluator = dict(metrics=[dict(type='AnomalyDetectionMetric')])
test_evaluator = val_evaluator

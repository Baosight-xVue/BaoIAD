# VisA evaluation config: inherits from nsa_rn18_256_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/nsa/nsa_rn18_256_visa.py \
#           --data_root data/visa --categories all --output runs/visa/nsa.json

_base_ = ['./nsa_rn18_256_mvtec_strict.py']

# Benchmark mode: SC (per-category)
benchmark_multi_class = False
benchmark_keep_dataloader_workers = False
benchmark_test_after_train = False
benchmark_result_selector = None
custom_hooks = [dict(type='MemoryBankHook')]
default_hooks = dict(checkpoint=dict(interval=10, save_last=True))
train_cfg = dict(val_interval=50)

data_root = 'data/visa'
randomness = dict(seed=42)
training_epochs_by_category = None

# Keep NSATrainDataset for training (it now supports VisA directory structure)
# Only override data_root and cls_names
train_dataloader = dict(
    _delete_=True,
    batch_size=64, num_workers=8, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='NSATrainDataset', author_source_init=True, data_root=data_root,
                 cls_names=['bottle'], anomaly_ratio=1.0, use_logistic_labels=True,
                 pipeline=[dict(type='PackADInputs')]),
)

# Test/val: use VisADataset
eval_dataset = dict(
    type='VisADataset', data_root=data_root, split='test', multi_class=True, cls_names=None,
    pipeline=[
        dict(type='LoadImage'),
        dict(type='LoadMask'),
        dict(type='ResizeAD', size=256),
        dict(type='NSATestTransform'),
        dict(type='ScaleNormalizeAD'),
        dict(type='PackADInputs'),
    ],
)
test_dataloader = dict(dataset=dict(_delete_=True, **eval_dataset))
val_dataloader = dict(
    _delete_=True, batch_size=32, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False), dataset=eval_dataset,
)
val_evaluator = dict(_delete_=True, metrics=[dict(type='AnomalyDetectionMetric')])
val_cfg = dict(_delete_=True)

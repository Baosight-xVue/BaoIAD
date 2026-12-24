# VisA evaluation config: inherits from pyramidflow_resnet18_1024_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/pyramidflow/pyramidflow_resnet18_1024_visa.py \
#           --data_root data/visa --categories all --output runs/visa/pyramidflow.json

_base_ = ['./pyramidflow_resnet18_1024_mvtec_strict.py']

randomness = dict(seed=42, deterministic=False)
custom_hooks = [dict(type='MemoryBankHook')]
default_hooks = dict(checkpoint=dict(type='CheckpointHook', interval=10, save_last=True))
param_scheduler = [dict(type='MultiStepLR', milestones=[80], gamma=0.1, by_epoch=True)]
train_cfg = dict(by_epoch=True, max_epochs=100, val_interval=100)
benchmark_result_selector = dict(mode='last')
benchmark_keep_checkpoint_hooks = False
test_evaluator = dict(_delete_=True, type='AnomalyDetectionMetric', resize_mask=256, image_score_field='pred_score_max')
val_evaluator = test_evaluator

model = dict(sort_template_by_path=False, persistent_template_loader=False, image_score_mode='mean', train_encoder_batchnorm=False,
             vn_dims=(0, 1), save_memory=False)
benchmark_category_cfg_options = dict(_delete_=True)
legacy_pipeline = {{_base_.legacy_pipeline}}
model['template_pipeline'] = legacy_pipeline

# Benchmark mode: SC (per-category)
benchmark_multi_class = False

# Override dataset to VisA
train_dataloader = dict(
    num_workers=4, pin_memory=False,
    sampler=dict(_delete_=True, type='DefaultSampler', shuffle=True, round_up=False),
    dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))
test_dataloader = dict(
    batch_size=2, num_workers=4, pin_memory=False,
    dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))
val_dataloader = dict(
    batch_size=2, num_workers=4, pin_memory=False,
    dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))

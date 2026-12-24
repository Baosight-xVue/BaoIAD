# VisA evaluation config: inherits from simplenet_wrn50_288_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/simplenet/simplenet_wrn50_288_visa.py \
#           --data_root data/visa --categories all --output runs/visa/simplenet.json

_base_ = ['./simplenet_wrn50_288_mvtec_strict.py']
legacy_pipeline = {{_base_.legacy_pipeline}}
model = dict(author_backbone_probe=False)
test_evaluator = dict(simplenet_release_pro=False)
val_evaluator = dict(simplenet_release_pro=False)
benchmark_result_selector = dict(_delete_=True, mode='best', metric='image_auroc')
benchmark_preserve_checkpoint_hooks = False
default_hooks = dict(checkpoint=dict(_delete_=True, type='CheckpointHook', interval=10, max_keep_ckpts=3))
log_processor = dict(num_digits=4)

# Benchmark mode: SC (per-category)
benchmark_multi_class = False

# VisA retains its existing loader, preprocessing and checkpoint policy.
dataset = dict(
    type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None,
    pipeline=legacy_pipeline,
)
train_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(**dataset, split='train'),
)
test_dataloader = dict(
    _delete_=True, batch_size=8, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(**dataset, split='test'),
)
val_dataloader = test_dataloader

"""DifferNet with the pinned author's original flow construction and image metrics."""

_base_ = ['./differnet_alexnet_256_mvtec_strict.py']

source_variant = 'differnet-author-9bdf026-alexnet'
model = dict(author_flow_order=True)
differnet_deploy_scale_profiles = True
test_evaluator = dict(metrics=[dict(type='AnomalyDetectionMetric', metrics=['image_auroc'])])
val_evaluator = test_evaluator

# The author's training and observer loaders each consume the global torch
# stream for sampling and rotations in the main process.
author_shuffle = dict(type='PersistentShuffleSampler', shuffle=True, round_up=False)
train_dataloader = dict(
    num_workers=0, persistent_workers=False, pin_memory=True, drop_last=False,
    sampler=author_shuffle,
)
val_dataloader = dict(
    num_workers=0, persistent_workers=False, pin_memory=True, drop_last=False,
    sampler=author_shuffle,
)
test_dataloader = dict(num_workers=0, persistent_workers=False)

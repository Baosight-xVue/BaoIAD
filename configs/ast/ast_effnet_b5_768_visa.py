# VisA evaluation config: inherits from ast_effnet_b5_768_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/ast/ast_effnet_b5_768_visa.py \
#           --data_root data/visa --categories all --output runs/visa/ast.json

_base_ = ['./ast_effnet_b5_768_mvtec_strict.py']

model = dict(
    backbone='tf_efficientnet_b5',
    mean_before_upsampling=False,
    author_rgb_training=False,
)

# Benchmark mode: SC (per-category)
benchmark_multi_class = False

# Keep the original VisA preprocessing route.
pipeline = [
    dict(type='LoadImage'),
    dict(type='LoadMask'),
    dict(type='ResizeAD', size=768),
    dict(type='NormalizeAD'),
    dict(type='PackADInputs'),
]
dataset = dict(type='VisADataset', data_root='data/visa', multi_class=True, pipeline=pipeline)
train_dataloader = dict(
    dataset=dataset,
    num_workers=4,
    persistent_workers=True,
    pin_memory=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
)
test_dataloader = dict(
    dataset=dataset,
    num_workers=4,
    persistent_workers=True,
    pin_memory=False,
)
val_dataloader = test_dataloader

val_evaluator = {{_base_.test_evaluator}}

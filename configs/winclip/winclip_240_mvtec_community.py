"""WinCLIP zero-shot prediction on the fixed Anomalib 240px input grid."""
_base_ = ['./winclip_256_mvtec.py']

custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.datasets.transforms.winclip'],
    allow_failed_imports=False,
)
source_variant = 'winclip-anomalib-0cc8e633-240-zero-shot'
inference_only = True
benchmark_eval_only = True
model = dict(community_240=True)
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil'),
    dict(type='WinClipCommunityInput'),
    dict(type='PackADInputs'),
]
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
optim_wrapper = None
param_scheduler = None
custom_hooks = []

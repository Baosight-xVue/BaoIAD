"""Author PatchFlow 768px image AUROC over all MVTec queries in one category."""

_base_ = ['../_base_/default_runtime.py', '../_base_/datasets/mvtec_ad.py']

custom_imports = dict(imports=['baoiad.registration', 'baoiad.models.detectors.patchflow_author'])
source_variant = 'patchflow-author-00e9cfe-efficientnet-b5'
inference_only = True
benchmark_eval_only = True
model = dict(type='PatchFlowAuthorDetector', author_source='', backbone_weights='',
             task_checkpoint='', category='bottle', branch='image')
test_dataloader = dict(
    batch_size=8,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(type='PatchFlowAuthorDataset', cls_names=['bottle'], multi_class=False,
                 pipeline=[dict(type='PatchFlowAuthorInput'), dict(type='PackADInputs')]),
)
test_evaluator = dict(_delete_=True, type='PatchFlowAuthorMetric', branch='image')
train_cfg = None
train_dataloader = None
val_cfg = None
val_dataloader = None
val_evaluator = None
custom_hooks = []
randomness = dict(seed=42, deterministic=True)

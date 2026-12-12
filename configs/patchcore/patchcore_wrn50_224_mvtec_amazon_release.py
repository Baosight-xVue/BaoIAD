"""Inference with the Amazon PatchCore WR50-224 release index."""
_base_ = [
    '../_base_/default_runtime.py',
    '../_base_/datasets/mvtec_ad.py',
]

source_variant = 'patchcore-amazon-fcaa92f-wr50-224'
inference_only = True
benchmark_eval_only = True
benchmark_multi_class = False
custom_hooks = []
model = dict(
    type='PatchCoreReleaseDetector', index_path='', category='carpet',
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='PatchCoreReleaseInput'),
    dict(type='PackADInputs'),
]
test_dataloader = dict(
    batch_size=1, dataset=dict(cls_names=['carpet'], multi_class=False, pipeline=test_pipeline),
)
test_evaluator = dict(type='PatchCoreAmazonMetric')
train_dataloader = None
val_dataloader = None
val_cfg = None
val_evaluator = None

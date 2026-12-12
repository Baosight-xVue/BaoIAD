# VisA evaluation config: inherits from differnet_alexnet_256_mvtec_strict.py, overrides dataset to VisA
# Usage: python tools/benchmark.py --config configs/differnet/differnet_alexnet_256_visa.py \
#           --data_root data/visa --categories all --output runs/visa/differnet.json

_base_ = ['./differnet_alexnet_256_mvtec_strict.py']

model = dict(author_feature_pyramid=False, data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'))
legacy_pipeline = {{_base_.legacy_pipeline}}

# Benchmark mode: SC (per-category)
benchmark_multi_class = False
benchmark_result_selector = dict(mode='best', metric='image_auroc')
benchmark_preserve_checkpoint_hooks = False
default_hooks = dict(checkpoint=dict(interval=10))
train_cfg = dict(val_interval=24)

# Override dataset to VisA
train_dataloader = dict(
    dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))
test_dataloader = dict(
    batch_size=16, dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))
val_dataloader = dict(
    batch_size=16, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='VisADataset', data_root='data/visa', multi_class=True, cls_names=None, pipeline=legacy_pipeline))

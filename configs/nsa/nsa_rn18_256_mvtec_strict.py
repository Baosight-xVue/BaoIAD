# NSA (logistic) config aligned with the official MVTec setting
# (Schluter et al., ECCV 2022).
# Key alignment points:
# - ResNet-18 backbone (not WRN-50-2)
# - Sigmoid + BCE supervision on logistic-intensity labels
# - One synthetic anomaly per training sample (official self-supervised task)
# - Dataset-side source-image state (`prev_idx`) and patch synthesis
# - Skip background logic for object categories
# - Object-class evaluation uses 256 input -> CenterCrop(224) -> Pad(16)
# - 320 epochs (560 for hazelnut/metal_nut/screw), cosine annealing from 1e-3 to 1e-6
# - Logistic-intensity label generation with per-category parameters
# - No extra Gaussian smoothing at inference
_base_ = ['../_base_/default_runtime.py']

data_root = 'data/mvtec_ad'
# Seed encoded in the published object and texture logistic settings.
randomness = dict(seed=923874273)

# Pinned train_mvtec.py EPOCHS for the logistic MVTec variant.
training_epochs_by_category = dict(
    bottle=320, cable=320, capsule=320, carpet=320, grid=320,
    hazelnut=560, leather=320, metal_nut=560, pill=320, screw=560,
    tile=320, toothbrush=320, transistor=320, wood=320, zipper=320,
)

train_pipeline = [
    dict(type='PackADInputs'),
]

# The detector crops objects and pads their probabilities back to 256.
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='ResizeAD', size=256, backend='pillow', official_pil=True, pil_interpolation='lanczos'),
    dict(type='NormalizeAD', mean=(0., 0., 0.), std=(255., 255., 255.)),
    dict(type='PackADInputs'),
]

# Keep fresh author-style workers at every iterator, including after epoch boundaries.
benchmark_keep_dataloader_workers = True
benchmark_test_after_train = True
benchmark_result_selector = dict(mode='last')
train_dataloader = dict(batch_size=64, num_workers=8, persistent_workers=False,
    sampler=dict(type='PersistentShuffleSampler', shuffle=True, round_up=False),
    worker_init_fn=dict(type='nsa_author_worker_init'),
    dataset=dict(
        type='NSATrainDataset',
        author_source_init=True,
        data_root=data_root,
        cls_names=['bottle'],
        anomaly_ratio=1.0,
        use_logistic_labels=True,
        median_filter_radius=5,
        pipeline=train_pipeline,
    ))
test_dataloader = dict(batch_size=32, num_workers=4, persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='MVTecADDataset', data_root=data_root, split='test',
                 cls_names=['bottle'], pipeline=test_pipeline))
val_dataloader = None
test_evaluator = dict(metrics=[dict(type='AnomalyDetectionMetric', nsa_release_pro=True)])
val_evaluator = None

model = dict(
    type='NSADetector',
    backbone=dict(type='RawBackbone', backbone_name='resnet18'),
    anomaly_ratio=1.0,
    seg_base_width=64,
    buffer_size=1000,
    gaussian_sigma=0.0,
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
    # Official MVTec reference uses logistic-intensity labels.
    use_logistic_labels=True,
    author_probability_bce=True,
)

# Original paper: Adam, cosine annealing 1e-3 → 1e-6 over 320 epochs
# Note: Some categories (hazelnut, metal_nut, screw) need 560 epochs
optim_wrapper = dict(
    optimizer=dict(type='Adam', lr=1e-3),
)
param_scheduler = [
    dict(type='CosineAnnealingLR', T_max=320, eta_min=1e-6, by_epoch=True),
]
# The original training run uses only Train, then writes the terminal state.
custom_hooks = [dict(type='NSAAuthorPreviewHook', interval=80)]
default_hooks = dict(checkpoint=dict(interval=-1, save_last=True))
train_cfg = dict(by_epoch=True, max_epochs=320)
val_cfg = None
test_cfg = dict(type='ADTestLoop')


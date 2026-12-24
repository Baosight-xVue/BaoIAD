"""Inference bundle for the accepted GLASS-j author release adapter."""

default_scope = 'baoiad'
custom_imports = dict(imports=['glass_author_reference'], allow_failed_imports=False)

model = dict(
    type='GLASSAuthorReferenceDetector',
    backbone=dict(
        type='GLASSAuthorProbeFeatureExtractor', backbone_name='wide_resnet50_2',
        pretrained=False, out_indices=(2, 3), frozen=True,
    ),
    image_size=288,
    strict=True,
    dtd_path=None,
)
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='SimpleNetAuthorInput', resize_size=288, image_size=288),
    dict(type='PackADInputs'),
]

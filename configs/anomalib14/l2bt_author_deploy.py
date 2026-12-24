"""Author L2BT VisA 1cls release deployment at the native inference shape."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.l2bt_author_runtime'], allow_failed_imports=False)
source_variant = 'l2bt-author-released-visa1cls-12'
native_require_cls_name = True
model = dict(
    type='L2BTAuthorDeployDetector',
    dino_source='l2bt-dino-source',
    dino_manifest='l2bt-dino-manifest',
    l2bt_students='l2bt-students-source',
    category='candle',
    source_max_side=1284,
)
test_pipeline = [
    dict(type='L2BTAuthorDeployInput'),
    dict(type='PackADInputs'),
]

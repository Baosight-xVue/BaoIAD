"""Published SuperADD MVTec AD 2 eight-category state and frozen 640 px DINO graphs."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.superadd_author_runtime'], allow_failed_imports=False)
source_variant = 'superadd-author-44cf251-public8'
native_require_cls_name = True
_categories = ('can', 'fabric', 'fruit_jelly', 'rice', 'sheet_metal', 'vial', 'wallplugs', 'walnuts')
model = dict(
    type='SuperADDAuthorDeployDetector',
    source_root='superadd-author-source',
    dinov3_root='superadd-author-dinov3-source',
    scope='superadd-author-scope',
    banks={name: f'superadd-author-bank-{name}.npz' for name in _categories},
    settings={name: f'superadd-author-settings-{name}' for name in _categories},
)
test_pipeline = [dict(type='SuperADDAuthorDeployInput'), dict(type='PackADInputs')]

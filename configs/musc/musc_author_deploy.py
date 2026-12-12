default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.musc_author_runtime'], allow_failed_imports=False)
source_variant = 'musc-author-72d58ad-clip-518-group'
native_require_cls_name = True
model = dict(
    type='MuScAuthorDeployDetector',
    backbone=dict(
        type='MuScAuthorVisualBackbone', author_source_root='musc-author-source',
        author_source_manifest='musc-author-manifest',
    ),
    feature_layers=[5, 11, 17, 23],
    r_list=[1, 3, 5],
    image_size=518,
    topmin_min=0.0,
    topmin_max=0.3,
    k_list=[1, 2, 3],
)
test_pipeline = [dict(type='MuScAuthorInput'), dict(type='PackADInputs')]

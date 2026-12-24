"""RD++ author MVTec category release deployment at the original inference shape."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.rdpp_author_runtime'], allow_failed_imports=False)
source_variant = 'rdpp-author-7f2ceb7-mvtec'
native_require_cls_name = True
model = dict(
    type='RDPPAuthorDeployDetector',
    source_root='rdpp-author-source',
    source_manifest='rdpp-author-source-manifest',
    category='toothbrush',
)
test_pipeline = [
    dict(type='RDPPAuthorDeployInput'),
    dict(type='PackADInputs'),
]

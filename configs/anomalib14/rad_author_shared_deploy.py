"""Frozen author RAD MVTec 15 deployment with the original streaming bank."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.rad_author_runtime'], allow_failed_imports=False)
source_variant = 'rad-author-f6b6a1c-shared-mvtec15-deploy'
native_require_cls_name = True
model = dict(
    type='RADAuthorDeployDetector',
    author_source='rad-author-source',
    encoder_weights='rad-author-encoder.pth',
    bank_path='rad-author-bank',
    bank_receipt='rad-author-bank-integrity',
    scope='rad-author-scope',
)
test_pipeline = [dict(type='RADAuthorInput'), dict(type='PackADInputs')]

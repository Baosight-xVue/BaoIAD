"""Export-only configuration for the immutable SAA+ author release."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.saaplus_author_runtime'], allow_failed_imports=False)
native_require_cls_name = True
model = dict(type='SAAPlusAuthorCohortDeployDetector', model_path='saaplus-author-assets',
             export_encoder=True)
test_pipeline = [dict(type='SAAPlusAuthorCohortInput')]

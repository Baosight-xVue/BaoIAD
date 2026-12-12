"""Fixed-author INP-Former multiclass deployment."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.inpformer_author_runtime'])
model = dict(type='InpformerAuthorDeployDetector', author_source='inpformer-source')
test_pipeline = [dict(type='InpformerAuthorDeployInput'), dict(type='PackADInputs')]

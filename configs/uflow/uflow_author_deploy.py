default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.uflow_author_runtime'], allow_failed_imports=False)
model = dict(
    type='UFlowAuthorDeployDetector',
    release_branch='auc',
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [dict(type='UFlowAuthorDeployInput')]

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.pyramidflow_author_runtime'], allow_failed_imports=False)
model = dict(
    type='PyramidFlowAuthorDeployDetector',
    encoder=None,
    channel=16,
    num_level=4,
    vn_dims=(0, 2, 3),
    template_path='pyramidflow-fitted-template',
    template_sha256='',
    template_tensor_sha256=[],
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='PyramidFlowAuthorDeployInput', image_size=256),
    dict(type='PackADInputs'),
]

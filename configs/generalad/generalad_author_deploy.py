default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.generalad_author_runtime'], allow_failed_imports=False)
source_variant = 'generalad-author-6d1bae2-selected'
native_require_cls_name = True
native_cuda_cudnn_tf32 = True
model = dict(
    type='GeneralADAuthorDeployDetector',
    author_network_source='generalad-network-source',
    class_name='toothbrush',
    arm='I',
    top_k=10,
    smoothing_sigma=16.0,
    smoothing_radius=18,
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [dict(type='GeneralADAuthorDeployInput'), dict(type='PackADInputs')]

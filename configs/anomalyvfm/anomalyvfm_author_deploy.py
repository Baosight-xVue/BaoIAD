default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.anomalyvfm_author_runtime'], allow_failed_imports=False)
source_variant = 'anomalyvfm-author-4da96b4-radio-7b99130-dora-768-fast'
native_cuda_cudnn_tf32 = True
model = dict(
    type='AnomalyVFMAuthorDeployDetector',
    author_src='anomalyvfm-author-source',
    author_manifest='anomalyvfm-author-manifest',
    radio_src='anomalyvfm-radio-source',
    radio_manifest='anomalyvfm-radio-manifest',
    radio_base='anomalyvfm-radio-base',
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)
test_pipeline = [dict(type='AnomalyVFMAuthorDeployInput'), dict(type='PackADInputs')]

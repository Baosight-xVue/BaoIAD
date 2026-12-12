"""Deploy the Amazon release with one encoder and all 15 original FAISS banks."""

_base_ = ['./patchcore_wrn50_224_mvtec_amazon_release.py']
custom_imports = dict(
    imports=['baoiad.registration', 'baoiad.deploy.patchcore_author_runtime'],
    allow_failed_imports=False,
)
source_variant = 'patchcore-amazon-fcaa92f-wr50-224-shared-cpu-author'
native_require_cls_name = True
model = dict(
    type='PatchCoreAmazonAuthorDeployDetector',
    _delete_=True,
    author_source='',
    author_manifest='',
    index_manifest='',
    backbone_checkpoint='',
    release_params='',
    release_indices={},
    data_preprocessor=dict(type='mmengine.model.ImgDataPreprocessor'),
)

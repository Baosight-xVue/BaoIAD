"""Published unified UniAD MVTec AD release, with the original 224 px inputs."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.uniad_author_runtime'], allow_failed_imports=False)
source_variant = 'uniad-author-a5b9d9d-mvtec-slurm8'
native_require_cls_name = True

model = dict(
    type='UniADAuthorDeployDetector',
    source_root='uniad-author-model',
    source_manifest='uniad-author-source-manifest',
    branch='slurm8',
)

test_pipeline = [
    dict(type='UniADAuthorDeployInput'),
    dict(type='PackADInputs'),
]

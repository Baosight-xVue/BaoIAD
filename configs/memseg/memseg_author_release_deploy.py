"""Official category-specific MemSeg release deployment."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.deploy.memseg_author_runtime'])
model = dict(
    type='MemSegAuthorDeployDetector',
    source_model='author-model-source',
    memory_bank='fitted-memory',
    memory_sha256='',
    category='bottle',
)
test_pipeline = [dict(type='MemSegAuthorDeployInput'), dict(type='PackADInputs')]

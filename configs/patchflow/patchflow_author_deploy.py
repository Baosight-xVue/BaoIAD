"""Shared deployment graph for the two author PatchFlow scoring branches."""

default_scope = 'baoiad'
custom_imports = dict(imports=['baoiad.models.detectors.patchflow_author'])
native_require_cls_name = True

model = dict(
    type='PatchFlowAuthorDeployDetector',
    author_source='patchflow-source',
    backbone_weights='patchflow-backbone',
    task_checkpoint='patchflow-task',
    category='bottle',
)
test_pipeline = [dict(type='PatchFlowAuthorDeployInput')]

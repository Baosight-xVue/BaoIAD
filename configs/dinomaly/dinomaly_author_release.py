"""Inference-only configuration for the Dinomaly-B MVTec and VisA release states."""

default_scope = 'baoiad'
model = dict(type='DinomalyAuthorReleaseDetector', reference_root='dinomaly-author-source')
test_pipeline = [
    dict(type='LoadImage', backend='pil'),
    dict(type='LoadMask', backend='pil', to_binary=False),
    dict(type='DinomalyReleaseInput'),
    dict(type='PackADInputs'),
]

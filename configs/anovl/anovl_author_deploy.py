"""Bound AnoVL author release with CPU adaptation and separate image graphs."""

default_scope = 'baoiad'
source_variant = 'anovl-author-openclip-e32-cpu-tta'
model = dict(type='AnoVLAuthorDeployDetector', dataset='mvtec')

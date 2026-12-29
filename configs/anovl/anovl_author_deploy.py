"""AnoVL author detector and its separate image graph exporter."""
_base_ = ['./anovl_author_mvtec.py']

source_variant = 'anovl-author-openclip-e32-cpu-tta'
deployment = dict(
    exporter='baoiad.deploy.anovl_author_bundle.export_anovl',
    loader='baoiad.deploy.anovl_author_bundle.AnoVLAuthorBundle',
)

"""AnoVL release VisA tiling and deterministic per-category adaptation."""
_base_ = ['./anovl_author_mvtec.py']

source_variant = 'anovl-3a70bfdae-visa-deterministic'
randomness = dict(seed=42, deterministic=False)
model = dict(dataset='visa', seed=42, deterministic=True)
test_dataloader = dict(dataset=dict(
    data_root='data/visa',
    pipeline=[dict(type='AnoVLReleaseInput', dataset='visa'), dict(type='PackADInputs')],
))

"""VisA inference with the released JIMS 2025 SuperSimpleNet checkpoint."""
_base_ = ['./supersimplenet_256_mvtec_jims_release.py']

model = dict(category='candle')
test_dataloader = dict(dataset=dict(
    type='VisADataset', data_root='data/visa', cls_names=['candle'],
))

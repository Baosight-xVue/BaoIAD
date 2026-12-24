"""Run-0 inference with the released JIMS 2025 SuperSimpleNet checkpoint."""
_base_ = ['./supersimplenet_256_mvtec_icpr_release.py']

source_variant = 'supersimplenet-jims-36903ed7'
model = dict(variant='jims')

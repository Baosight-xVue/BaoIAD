"""Reproduce the pinned ICPR release's historical metric protocol."""

_base_ = ['./supersimplenet_256_mvtec_icpr_release.py']

# Do not inherit generic-evaluator-only options into the author metric.
test_evaluator = dict(
    _delete_=True,
    type='SuperSimpleNetAuthorMetric',
)

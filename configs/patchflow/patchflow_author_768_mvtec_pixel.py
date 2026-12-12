"""Author PatchFlow pixel AUROC over the anomaly-only MVTec query branch."""

_base_ = ['./patchflow_author_768_mvtec.py']

model = dict(branch='pixel')
test_dataloader = dict(dataset=dict(
    pixel_only=True,
    pipeline=[dict(type='PatchFlowAuthorInput', pixel_only=True), dict(type='PackADInputs')],
))
test_evaluator = dict(branch='pixel')

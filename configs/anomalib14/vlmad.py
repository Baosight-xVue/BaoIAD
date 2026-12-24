"""Pinned local-HF VLM-AD classification-only carpet protocol."""

_task_root = "{{$BAOIAD_ARTIFACT_ROOT:./artifacts}}"
_revision = "c916e6cdcd760b4cecd1dd4907f84ac649f93b23"
_model_path = (
    _task_root + "/assets/hf/llava-hf/llava-v1.6-vicuna-7b-hf/" + _revision
)

_base_ = ["../_base_/default_runtime.py", "../_base_/datasets/mvtec_ad.py"]
custom_imports = dict(
    imports=[
        "baoiad.registration",
        "baoiad.models.detectors.anomalib14_special",
        "baoiad.evaluation.vlm_classification_metric",
    ],
    allow_failed_imports=False,
)
source_variant = "anomalib-0cc8e633-vlm-ad-hf-corrected-generated-suffix-strict-binary"
benchmark_result_selector = dict(mode="last")
protocol_gate = dict(
    status="READY_AFTER_PINNED_LOCAL_MATERIAL_AND_REFERENCE_MANIFEST_VERIFICATION",
    backend="huggingface-local",
    paid_or_remote_api_forbidden=True,
    network_access_forbidden=True,
    model_revision=_revision,
    generation=dict(max_new_tokens=100, do_sample=False),
    reference_policy="frozen zero-shot; no reference images",
    parsing_variant="engineering-corrected strict YES/NO on generated suffix; differs from upstream full-sequence startswith-Y",
    output_contract="binary pred_label plus explanation; no pred_score or pixel map",
)

model = dict(
    type="VLMADDetector",
    backend="huggingface-local",
    model_name="llava-hf/llava-v1.6-vicuna-7b-hf",
    model_path=_model_path,
    model_revision=_revision,
    max_new_tokens=100,
    local_device="cuda",
    reference_image_paths=(),
)
train_dataloader = None
test_dataloader = dict(
    batch_size=1,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(cls_names=["carpet"], multi_class=False),
)
val_dataloader = None
test_evaluator = dict(type="VLMClassificationMetric")
val_evaluator = None
optim_wrapper = None
param_scheduler = None
train_cfg = None
val_cfg = None
test_cfg = dict(type="ADTestLoop")
randomness = dict(seed=42, deterministic=True)

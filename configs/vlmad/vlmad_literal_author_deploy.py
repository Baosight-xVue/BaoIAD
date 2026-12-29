"""Pinned Anomalib FP32 native LLaVA classifier and token provenance."""

default_scope = "baoiad"
custom_imports = dict(imports=["baoiad.deploy.vlmad_literal_runtime"], allow_failed_imports=False)
source_variant = "anomalib-0cc8e633-vlmad-hf-fp32-literal-full-decode"
native_cuda_cudnn_tf32 = True
model = dict(type="VLMADLiteralDeployDetector", backend="huggingface-local",
             model_path="vlmad-generator", model_binding="vlmad-model-binding")
test_pipeline = [dict(type="VLMADLiteralPathInput"), dict(type="PackADInputs")]

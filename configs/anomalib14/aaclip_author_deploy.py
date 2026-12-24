"""Fixed author-source Text5/Image15 or Text5/Image20 inference."""

default_scope = "baoiad"
custom_imports = dict(imports=["baoiad.deploy.aaclip_author_runtime"], allow_failed_imports=False)
source_variant = "aaclip-author-fixed-text5-image-state"
native_require_cls_name = True
# The pinned Torch 2.3.1 author worker uses cuDNN TF32 with CUDA matmul TF32 disabled.
native_cuda_cudnn_tf32 = True
model = dict(type="AACLIPAuthorDeployDetector", author_source="aaclip-author-source")
test_pipeline = [dict(type="AACLIPAuthorInput"), dict(type="PackADInputs")]

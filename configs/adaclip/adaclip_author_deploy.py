"""Author AdaCLIP cross-dataset release with image-conditioned prompts."""

default_scope = "baoiad"
custom_imports = dict(imports=["baoiad.deploy.adaclip_author_runtime"], allow_failed_imports=False)
source_variant = "adaclip-author-published-mvtec-or-visa"
native_require_cls_name = True
model = dict(type="AdaCLIPAuthorDeployDetector", reference_source="adaclip-author-source",
             historical_rng="adaclip-historical-rng", dataset="mvtec")
test_pipeline = [dict(type="AdaCLIPAuthorInput"), dict(type="PackADInputs")]

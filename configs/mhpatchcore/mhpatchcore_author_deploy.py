"""MH-PatchCore author CPU release with one shared encoder and frozen class state."""

_base_ = ["../_base_/default_runtime.py"]
custom_imports = dict(imports=["baoiad.deploy.mhpatchcore_author_runtime"], allow_failed_imports=False)
source_variant = "mhpatchcore-fecde8b1c764-streaming-mvtec-cpu"
native_require_cls_name = True
model = dict(
    type="MHPatchCoreAuthorDeployDetector",
    author_source="mhpc-author-source",
    frozen_scope="mhpc-frozen-scope",
    backbone_checkpoint="mhpc-backbone",
    fitted_root="mhpc-fitted-root",
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
test_pipeline = [dict(type="MHPatchCoreAuthorInput")]

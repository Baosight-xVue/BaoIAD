"""Native inference for one checkpoint from the STFPM author-release roster."""

default_scope = "baoiad"
source_variant = "stfpm-author-resnet18-ms3-released-student-2598a5e35fd0"
model = dict(
    type="STFPMAuthorReleaseDetector",
    data_preprocessor=dict(type="mmengine.model.ImgDataPreprocessor"),
)
test_pipeline = [
    dict(type="LoadImage", backend="pil", to_rgb=True),
    dict(type="CSFlowAuthorInput", image_size=256),
    dict(type="PackADInputs"),
]

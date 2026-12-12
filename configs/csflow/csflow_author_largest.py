"""CS-Flow inference with the maximum anomaly map across scales at 256 px."""

_base_ = ["./csflow.py"]

source_variant = (
    "author-largest-map-only; Anomalib256 backbone/weights/training and "
    "all-scale image score unchanged; NOT 768 author reproduction"
)
inference_only = True
load_from = (
    "{{$BAOIAD_ARTIFACT_ROOT:./artifacts}}/"
    "checkpoints/csflow_256.pth"
)

model = dict(anomaly_map_mode="max")

train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
val_dataloader = None
val_cfg = None
val_evaluator = None

"""Inference-only author-largest CS-Flow map diagnostic.

This reuses the frozen 256px Anomalib checkpoint.  It changes only the native
anomaly-map aggregation from ALL to MAX; it is not a 768px author reproduction.
"""

_base_ = ["./csflow.py"]

source_variant = (
    "author-largest-map-only; Anomalib256 backbone/weights/training and "
    "all-scale image score unchanged; NOT 768 author reproduction"
)
inference_only = True
load_from = (
    "{{$BAOIAD_ARTIFACT_ROOT:./artifacts}}/"
    "runs/formal-train-csflow-carpet-seed42/job/last.pth"
)

model = dict(anomaly_map_mode="max")

train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
val_dataloader = None
val_cfg = None
val_evaluator = None

diagnostic_metadata = dict(
    protocol_identity=(
        "author-largest-map-only; Anomalib256 backbone/weights/training and "
        "all-scale image score unchanged; NOT 768 author reproduction"
    ),
    historical_diagnostic_pixel_auroc_percent=86.567,
    historical_value_scope="diagnostic MAX map on reused Test predictions",
    checkpoint_sha256=(
        "6fde413e88cfe9f08691cb5befa231a5adc9570b99ff2609aabaddbaf44cf777"
    ),
    formal_result_replacement=False,
    training_or_refit=False,
    test_selection=False,
)

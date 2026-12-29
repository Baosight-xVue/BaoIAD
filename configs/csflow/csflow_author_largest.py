"""Use the largest 256 px CS-Flow map and keep the all-scale image score."""

_base_ = ["./csflow.py"]

source_variant = "csflow-256-largest-map"
inference_only = True
load_from = "{{$BAOIAD_CSFLOW_CHECKPOINT:work_dirs/csflow/last.pth}}"

model = dict(anomaly_map_mode="max")

train_dataloader = None
train_cfg = None
optim_wrapper = None
param_scheduler = None
val_dataloader = None
val_cfg = None
val_evaluator = None

# SPDX-License-Identifier: Apache-2.0
"""MMEngine lifecycle for optional, pinned Anomalib numerical cores.

Only torch cores are reused. Dataset loading, optimization, fit passes,
checkpointing and evaluation belong to BaoIAD; no Anomalib Engine is created.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

import torch
from torch import Tensor

from baoiad.models.base_ad_model import BaseADModel
from baoiad.optional import OptionalDependencyError, optional_dependency_message
from baoiad.structures import ADDataSample

ANOMALIB_COMMIT = "0cc8e6331a2a667fdb286b981d335393dc846383"


def require_module(import_name: str, feature: str, *, extra: str = "anomalib") -> ModuleType:
    """Import one pinned Anomalib module with an actionable optional-extra error."""
    try:
        return import_module(import_name)
    except ModuleNotFoundError as exc:
        missing_name = exc.name or import_name
        raise OptionalDependencyError(
            optional_dependency_message(
                extra=extra,
                feature=feature,
                import_name=missing_name,
            ),
            name=missing_name,
        ) from exc


def require_core(module: str, name: str) -> Any:
    return getattr(require_module(f"anomalib.models.image.{module}", name), name)


class AnomalibCoreDetector(BaseADModel):
    """Shared output contract; inputs are already protocol-preprocessed tensors."""

    def __init__(self, data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

    def _pack_predictions(self, output: Any, data_samples=None) -> list[ADDataSample]:
        if isinstance(output, tuple) and not hasattr(output, "pred_score"):
            score, anomaly_map = output
        else:
            score = output.pred_score
            anomaly_map = getattr(output, "anomaly_map", None)
        if score is None:
            raise RuntimeError("The method did not produce an image anomaly score.")
        score = score.reshape(-1)
        if not torch.isfinite(score).all():
            raise FloatingPointError("Non-finite raw anomaly scores.")
        samples = data_samples if data_samples is not None else [ADDataSample() for _ in score]
        if len(samples) != len(score):
            raise ValueError("Prediction and data-sample batch sizes differ.")
        for i, sample in enumerate(samples):
            sample.pred_score = score[i].detach()
            if anomaly_map is not None:
                value = anomaly_map[i].detach()
                if value.ndim == 2:
                    value = value.unsqueeze(0)
                if value.ndim != 3 or value.shape[0] != 1 or not torch.isfinite(value).all():
                    raise ValueError("Expected a finite single-channel raw anomaly map.")
                sample.pred_anomaly_map = value
        return samples

    @torch.no_grad()
    def _predict(self, inputs: Tensor, data_samples=None):
        # Inference must not permanently change the caller's training state.
        was_training = self.training
        self.eval()
        try:
            return self._pack_predictions(self.core(inputs), data_samples)
        finally:
            self.train(was_training)


class TrainableCoreDetector(AnomalibCoreDetector):
    """Common MMEngine dispatch for trainable raw Anomalib cores."""

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        inputs = self._stack_inputs(inputs)
        if mode == "loss":
            return self._loss(inputs, data_samples)
        if mode == "predict":
            return self._predict(inputs, data_samples)
        if mode == "tensor":
            return self.core(inputs)
        raise RuntimeError(f'Invalid mode "{mode}".')

    def _loss(self, inputs: Tensor, data_samples=None) -> dict[str, Tensor]:
        raise NotImplementedError

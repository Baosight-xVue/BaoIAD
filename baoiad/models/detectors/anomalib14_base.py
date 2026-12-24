# SPDX-License-Identifier: Apache-2.0
"""MMEngine lifecycle for optional, pinned Anomalib numerical cores.

Only torch cores are reused. Dataset loading, optimization, fit passes,
checkpointing and evaluation belong to BaoIAD; no Anomalib Engine is created.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch
from torch import Tensor

from baoiad.models.base_ad_model import BaseADModel
from baoiad.optional import OptionalDependencyError, optional_dependency_message
from baoiad.structures import ADDataSample

ANOMALIB_COMMIT = "0cc8e6331a2a667fdb286b981d335393dc846383"


def require_core(module: str, name: str) -> Any:
    """Import lazily so the original 37 methods do not need these extras."""
    try:
        return getattr(import_module(f"anomalib.models.image.{module}"), name)
    except ModuleNotFoundError as exc:
        raise OptionalDependencyError(
            optional_dependency_message(
                extra="anomalib14", feature=name, import_name=exc.name or module
            ), name=exc.name or module,
        ) from exc


class Anomalib14CoreDetector(BaseADModel):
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


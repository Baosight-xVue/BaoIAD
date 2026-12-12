# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from baoiad.models.detectors import anomalib_core
from baoiad.models.detectors.anomalib_core import AnomalibCoreDetector
from baoiad.registry import MODELS


@MODELS.register_module(force=True)
class AnomalyVFMDetector(AnomalibCoreDetector):
    """Frozen, pretrained AnomalyVFM raw core (no Lightning/Engine lifecycle)."""

    def __init__(self, data_preprocessor=None, init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        core_cls = anomalib_core.require_core("anomalyvfm.torch_model", "AnomalyVFMModel")
        self.core = core_cls()
        self.core.eval()
        for parameter in self.core.parameters():
            parameter.requires_grad = False

    def forward(self, inputs, data_samples=None, mode: str = "tensor"):
        inputs = self._stack_inputs(inputs)
        if mode == "loss":
            raise RuntimeError("AnomalyVFM is pretrained zero-shot and has no Bao training loss.")
        if mode == "predict":
            return self._predict(inputs, data_samples)
        if mode == "tensor":
            return self.core(inputs)
        raise RuntimeError(f'Invalid mode "{mode}".')

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()
        return self
